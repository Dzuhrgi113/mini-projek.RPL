# -*- coding: utf-8 -*-
with open('app.py', 'r', encoding='utf-8') as f:
    text = f.read()

target = 'color: #1570ef !important;\n    background: #ffffff !important;\n    font-weight: 700 !important;\n    box-shadow: 0 2px 6px rgba(21, 112, 239, 0.18), 0 1px 3px rgba(16, 24, 40, 0.08) !important;\n    border: 1px solid rgba(226, 232, 240, 0.8) !important;'

replacement = 'color: #ffffff !important;\n    background: #0f2942 !important;\n    font-weight: 700 !important;\n    box-shadow: 0 4px 12px rgba(15, 41, 66, 0.25) !important;\n    border: 1px solid #0f2942 !important;\n    border-radius: 10px !important;\n  }\n  .stTabs [aria-selected="true"] p {\n    color: #ffffff !important;'

if target.replace('\n', '\r\n') in text:
    text = text.replace(target.replace('\n', '\r\n'), replacement.replace('\n', '\r\n'), 1)
    print('Updated tab styling!')
elif target in text:
    text = text.replace(target, replacement, 1)
    print('Updated LF')
else:
    print('Target not matched')

with open('app.py', 'w', encoding='utf-8') as f:
    f.write(text)

