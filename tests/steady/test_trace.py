import pytest

import timflow.steady as tfs


@pytest.mark.parametrize(
    ("tmax", "xmax", "message"),
    [
        (1.5, 1.75, "reached tmax"),
        (2.0, 3.0, "reached tmax"),
        (3.0, 1.5, "reached window boundary"),
        (1.5, 1.5, "reached window boundary"),
    ],
)
def test_traceline_terminates_on_last_step(tmax, xmax, message):
    ml = tfs.ModelMaq(poraq=0.25)
    tfs.Uflow(ml, slope=0.25, angle=0)  # unit velocity
    ml.solve(silent=True)

    tr = tfs.traceline(
        ml, 0, 0, 0.5, hstepmax=1, tmax=tmax, nstepmax=2, win=[-1, xmax, -1, 1]
    )

    assert tr["complete"]
    assert tr["message"] == message
    assert tr["total_travel_time"] == pytest.approx(min(tmax, xmax))


@pytest.mark.filterwarnings("error:nstepmax reached")
def test_capturezone_warns_only_for_unreached_tmax():
    ml = tfs.ModelMaq()
    well = tfs.Well(ml, Qw=1)
    ml.solve(silent=True)

    traces = well.capturezone(nt=2, hstepmax=1, tmax=0.01, nstepmax=1)
    assert all(tr["message"] == "reached tmax" for tr in traces)

    with pytest.warns(UserWarning, match="nstepmax reached before reaching tmax in 2"):
        traces = well.capturezone(nt=2, hstepmax=1, tmax=10, nstepmax=1)
    assert all(not tr["complete"] for tr in traces)

    traces = well.capturezone(nt=2, hstepmax=1, nstepmax=1)
    assert all(tr["message"] == "reached nstepmax iterations" for tr in traces)
