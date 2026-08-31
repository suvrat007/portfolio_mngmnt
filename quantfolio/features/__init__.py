"""Feature packages.

One directory per feature, each a full vertical slice:

    constants.py   every literal the feature uses -- nothing else has one
    compute.py     the maths; no Streamlit, no plotting
    chart.py       the figure and its table twin; no maths
    panel.py       the Streamlit surface; no maths, no figure construction

Reading a feature means reading one directory. Changing a label, a colour or a
window bound means editing one file.
"""
