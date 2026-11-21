# -*- coding: utf-8 -*-
with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

bad = '''  .stTabs [aria-selected="true"] {{
    color: #ffffff !important;
    background: #0f2942 !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px rgba(15, 41, 66, 0.25) !important;
    border: 1px solid #0f2942 !important;
    border-radius: 10px !important;
  }
  .stTabs [aria-selected="true"] p {{
    color: #ffffff !important;
  }}}'''

good = '''  .stTabs [aria-selected="true"] {{
    color: #ffffff !important;
    background: #0f2942 !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 12px rgba(15, 41, 66, 0.25) !important;
    border: 1px solid #0f2942 !important;
    border-radius: 10px !important;
  }}
  .stTabs [aria-selected="true"] p {{
    color: #ffffff !important;
  }}'''

text = text.replace(bad, good)

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(text)
print("Fixed braces completely!")
