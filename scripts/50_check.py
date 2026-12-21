"""Public smoke test. Python standard library, no clinical files or database needed."""
from pathlib import Path
import ast,hashlib,base64,json
root=Path(__file__).resolve().parents[1]
for f in (root/'scripts').glob('*.py'):ast.parse(f.read_text(encoding='utf-8-sig'))
html=(root/'docs/index.html').read_text(encoding='utf8')
assert html==(root/'docs/calculator.html').read_text(encoding='utf8')
js=html.split('<script>')[1].split('</script>')[0]
assert 'sha256-'+base64.b64encode(hashlib.sha256(js.encode()).digest()).decode() in html
assert "connect-src 'none'" in html and 'cs46-local-v1' in js
assert not any(x in html for x in ['fetch(', 'XMLHttpRequest', 'localStorage','sendBeacon','https://'])
assert '9999999' in (root/'sql/03_nwicu_cs.sql').read_text(encoding='utf-8-sig')
assert 'bad_ca' in (root/'sql/02_eicu_cs.sql').read_text(encoding='utf-8-sig')
dep=root/'sql/cs_sofa_v1'
assert all((dep/(x+'.sql')).exists() for x in ['first_day_sofa','pivoted_blood_pressure_eicu','pivoted_vent_eicu'])
assert all(q.strip().lower().startswith('select ') for q in json.loads((dep/'source_queries.json').read_text()).values())
print('Data-free source checks passed.')

