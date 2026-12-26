from pathlib import Path
import json
root=Path(__file__).resolve().parent
model=json.loads((root/'web_model.json').read_text(encoding='utf-8'))
template=(root/'dashboard_template.html').read_text(encoding='utf-8')
assert template.count('__MODEL_JSON__')==1
(root/'index.html').write_text(template.replace('__MODEL_JSON__',json.dumps(model,separators=(',',':'))),encoding='utf-8')
print("Built index.html (standalone app; open in browser)")
