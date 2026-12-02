"""Experimental automatic GCS fitting from multi-view difference FITS maps."""
import io
import json
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import astropy.units as u
from astropy.io import fits
from astropy.coordinates import SkyCoord
from sunpy.map import Map
from sunpy.coordinates import frames
from PyThea.geometrical_models import gcs
from scipy.ndimage import gaussian_filter, binary_closing, label
from scipy.spatial import ConvexHull
from scipy.optimize import differential_evolution
from matplotlib.path import Path

st.title("Automatic GCS fitting (experimental)")
st.write("Upload calibrated, coaligned running- or base-difference coronagraph FITS maps from at least two spacecraft at nearly the same time. The routine detects bright structures and fits the actual PyThea GCS geometry with evolutionary optimization. No trained neural network is used.")
uploads = st.file_uploader("Difference FITS maps", type=["fits","fts","fit"], accept_multiple_files=True)
percentile = st.slider("Bright-pixel percentile", 80, 99, 95)
inner = st.number_input("Inner exclusion radius (solar radii)", 1.0, 10.0, 2.5)
outer = st.number_input("Outer exclusion radius (solar radii)", 3.0, 40.0, 15.0)
iterations = st.slider("Optimization generations", 5, 60, 15)
st.caption("Use instrument-specific field of view and inspect the detected mask. A shock, stars, streamers or multiple CMEs can confuse this method.")
names = ["longitude_deg","latitude_deg","height_Rsun","half_angle_deg","aspect_ratio","tilt_deg"]

def make_model(p, date):
    lon,lat,h,a,k,t = p
    center = SkyCoord(lon*u.deg, lat*u.deg, gcs.rcenter_(h*u.R_sun,a*u.deg,k),
                      frame=frames.HeliographicStonyhurst, obstime=date, observer="earth")
    return gcs(center,h*u.R_sun,a*u.deg,k,t*u.deg,nbvertsl=6,nbvertcirc=12,nbvertcircshell=24)

def prep(upload):
    with fits.open(io.BytesIO(upload.getvalue())) as hdul:
        hdu = next(h for h in hdul if h.data is not None and h.data.ndim == 2)
        m = Map(np.array(hdu.data,dtype=float),hdu.header)
    # Accessing observer coordinates requires valid calibrated FITS metadata.
    if not all(key in m.meta for key in ("hgln_obs","hglt_obs","dsun_obs")) and not all(key in m.meta for key in ("crln_obs","crlt_obs","dsun_obs")):
        raise ValueError("FITS must provide spacecraft observer coordinates (HGLN/HGLT/DSUN or CRLN/CRLT/DSUN).")
    ny,nx = m.data.shape
    step = max(1,int(np.ceil(max(nx,ny)/192)))
    yy,xx = np.mgrid[0:ny:step,0:nx:step]
    world = m.pixel_to_world(xx*u.pix, yy*u.pix).transform_to(m.coordinate_frame)
    radius = np.hypot(world.Tx.to_value(u.arcsec),world.Ty.to_value(u.arcsec))/m.rsun_obs.to_value(u.arcsec)
    d = m.data[::step,::step]
    valid = np.isfinite(d)&(radius>=inner)&(radius<=outer)
    if valid.sum()<100: raise ValueError("Insufficient valid field of view.")
    smooth = gaussian_filter(np.where(valid,d,np.median(d[valid])),1)
    threshold = np.percentile(smooth[valid],percentile)
    if threshold <= 0: raise ValueError("No positive difference signal above threshold.")
    mask = binary_closing((smooth>threshold)&valid,iterations=2)&valid
    labs,n = label(mask)
    if n==0: raise ValueError("No connected bright structure detected.")
    counts=np.bincount(labs.ravel()); counts[0]=0
    mask=labs==counts.argmax()
    points=np.column_stack((xx[mask],yy[mask]))
    if len(points)<10: raise ValueError("Detected structure is too small.")
    hull=ConvexHull(points)
    target=Path(points[hull.vertices]).contains_points(np.column_stack((xx.ravel(),yy.ravel()))).reshape(xx.shape)&valid
    return m,xx,yy,valid,mask,target

def projected(model, view):
    m,xx,yy,valid,mask,target=view
    px,py=m.world_to_pixel(model.coordinates.transform_to(m.coordinate_frame))
    points=np.column_stack((px.to_value(u.pix),py.to_value(u.pix)))
    points=points[np.isfinite(points).all(axis=1)]
    hull=ConvexHull(points)
    return points[hull.vertices]

def score(p,views,date):
    try:
        model=make_model(p,date)
        losses=[]
        for view in views:
            m,xx,yy,valid,mask,target=view
            poly=projected(model,view)
            predicted=Path(poly).contains_points(np.column_stack((xx.ravel(),yy.ravel()))).reshape(xx.shape)&valid
            union=np.count_nonzero(predicted|target)
            losses.append(1-np.count_nonzero(predicted&target)/max(union,1))
        return float(np.mean(losses))
    except (ValueError,ArithmeticError,RuntimeError):
        return 1.0

if uploads and len(uploads)>=2:
    try:
        views=[prep(f) for f in uploads]
        observers=[v[0].observer_coordinate for v in views]
        separation=max(a.separation(b).to_value(u.deg) for a in observers for b in observers)
        dates=[v[0].date for v in views]
        dt=max(abs((a-b).to_value(u.min)) for a in dates for b in dates)
        st.write(f"Maximum observer separation: {separation:.1f} degrees; time span: {dt:.1f} minutes")
        for f,view in zip(uploads,views):
            m,xx,yy,valid,mask,target=view
            fig,ax=plt.subplots()
            lo,hi=np.percentile(m.data[np.isfinite(m.data)],[5,99])
            ax.imshow(m.data,origin="lower",cmap="gray",vmin=lo,vmax=hi)
            ax.contour(xx,yy,mask,levels=[.5],colors=["orange"])
            ax.set_title(f.name+" — detected structure")
            st.pyplot(fig); plt.close(fig)
        if separation<10 or dt>30:
            st.error("Use more widely separated observers and near-simultaneous images.")
        elif outer<=inner:
            st.error("Outer radius must exceed inner radius.")
        elif st.button("Run automatic GCS fit",type="primary"):
            bounds=[(-180,180),(-75,75),(max(2.5,inner),outer),(5,75),(.08,.8),(-90,90)]
            with st.spinner("Searching GCS parameter space..."):
                result=differential_evolution(score,bounds,args=(views,dates[0]),maxiter=iterations,popsize=5,seed=42,polish=False)
            model=make_model(result.x,dates[0])
            params=dict(zip(names,map(float,result.x)))
            params.update({"obstime":dates[0].isot,"mean_silhouette_IoU":float(1-result.fun)})
            st.session_state["auto_gcs_result"]=params
        if "auto_gcs_result" in st.session_state:
            params=st.session_state["auto_gcs_result"]
            if params["obstime"]==dates[0].isot:
                st.json(params)
                model=make_model([params[n] for n in names],dates[0])
                for f,view in zip(uploads,views):
                    m,xx,yy,valid,mask,target=view
                    fig,ax=plt.subplots()
                    lo,hi=np.percentile(m.data[np.isfinite(m.data)],[5,99])
                    ax.imshow(m.data,origin="lower",cmap="gray",vmin=lo,vmax=hi)
                    ax.contour(xx,yy,mask,levels=[.5],colors=["orange"])
                    px,py=m.world_to_pixel(model.coordinates.transform_to(m.coordinate_frame))
                    ax.scatter(px.value,py.value,s=1,c="lime")
                    ax.set_xlim(0,m.data.shape[1]); ax.set_ylim(0,m.data.shape[0])
                    ax.set_title(f.name+" — GCS overlay")
                    st.pyplot(fig); plt.close(fig)
                st.download_button("Download candidate parameters",json.dumps(params,indent=2),"automatic_gcs.json","application/json")
                st.warning("Candidate fit only. IoU is a geometry overlap score, not a calibrated confidence. Inspect all overlays and transfer the six parameters to the manual PyThea interface for refinement. This JSON is not a native PyThea fitting file.")
    except Exception as exc:
        st.error(f"Unable to process these maps: {exc}")
else:
    st.info("Upload at least two suitable difference FITS files to begin.")
