"""v1.14.3: platform-wide legend placement (core.report_store.tidy_legend, applied to every st.plotly_chart)."""
import os
import sys

import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analytics import charts as ch  # noqa: E402
from core.report_store import tidy_legend  # noqa: E402


def _fig(n=4, **lay):
    f = go.Figure([go.Scatter(x=[1, 2, 3], y=[i, i + 1, i], name=f"series {i}") for i in range(n)])
    f.update_layout(**lay)
    return f


def test_default_horizontal_legend_moves_below_axis_title():
    f = tidy_legend(_fig(legend=dict(orientation="h"), xaxis_title="Year", height=360, margin=dict(b=10)))
    lg = f.layout.legend
    assert lg.yref == "container" and lg.y == 0 and lg.yanchor == "bottom" and lg.xanchor == "center"
    assert f.layout.margin.b >= 58 + 26 + 22                # ticks + axis title + one legend row
    b = f.layout.margin.b
    assert tidy_legend(f).layout.margin.b == b              # idempotent


def test_academic_style_keeps_source_note_between_axis_and_legend():
    f = _fig(3)
    ch.style_academic(f, title="T", x_title="Year", y_title="Y", source="Source: FAOSTAT", legend="bottom")
    tidy_legend(f)
    note = [a for a in f.layout.annotations if a.text == "Source: FAOSTAT"][0]
    assert f.layout.legend.yref == "container" and note.yref == "paper" and -1 < note.y < 0 and note.yanchor == "top"


def test_other_legends_untouched():
    for lay in (dict(), dict(legend=dict(orientation="h", y=1.02, yanchor="bottom")), dict(showlegend=False)):
        f = tidy_legend(_fig(**lay))
        assert f.layout.legend.yref is None
    one = tidy_legend(_fig(1, legend=dict(orientation="h")))
    assert one.layout.legend.yref is None                   # a single trace shows no legend
    s = make_subplots(rows=1, cols=2)
    s.add_trace(go.Scatter(y=[1, 2], name="a"), 1, 1)
    s.add_trace(go.Scatter(y=[2, 1], name="b"), 1, 2)
    s.update_layout(legend=dict(orientation="h"))
    assert tidy_legend(s).layout.legend.yref == "container"
