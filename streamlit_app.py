"""Launch the upstream PyThea GUI without modifying its scientific code."""
from pathlib import Path
import PyThea

app = Path(PyThea.__file__).resolve().parent / 'PyThea_app.py'
if not app.is_file():
    raise FileNotFoundError(f'PyThea application not found: {app}')
# Execute in the current Streamlit script context.
exec(compile(app.read_bytes(), str(app), 'exec'), {'__name__': '__main__', '__file__': str(app)})
