"""The dashboard's scripts under Node, with just enough of a page around them to run."""

from __future__ import annotations

import json
import shutil
import subprocess
from importlib import resources
from typing import Any

import pytest

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")

# A page whose elements accept everything, a server that answers PUTs, and a user.
PAGE = r"""
const node = () => ({
  textContent: "", value: "", style: {}, dataset: {}, options: [], children: [],
  classList: { add() {}, remove() {}, toggle() {} },
  append() {}, replaceChildren() {}, addEventListener() {}, removeAttribute() {},
});
const nodes = {};
const document = {
  getElementById: (id) => nodes[id] || (nodes[id] = node()),
  createElement: node, addEventListener() {},
};
const window = { addEventListener() {} };
const history = { replaceState() {} };
const Team = { on: false };
const sent = [], asked = [];
let online = true, answer = true;
const confirm = (question) => { asked.push(question); return answer; };
async function fetch(url, opts) {
  sent.push(`${(opts && opts.method) || "GET"} ${url}`);
  if (!online) throw new Error("offline");
  const ok = !!opts; // what comes after leaving does not matter here: every GET fails
  const saved = { cameras: {}, labels: ["block"], segments: [] };
  return { ok, status: ok ? 200 : 500, json: async () => saved };
}
"""

LEAVE = r"""
function edit() { // one frame of a new object, painted on the open episode, and a step's name
  Masks.camera = "cam";
  addMaskObject("block");
  Masks.decoded.set(`cam|${Masks.object}|3`, new Uint8Array(16).fill(1));
  Masks.dirty.set(`cam|${Masks.object}`, new Set([3]));
  S.ep.labels = { segments: [{ t_start: 0, t_end: 1, label: "typed" }] };
  saveSteps(60000);
}
function reset() {
  S.datasets = [{ id: "one", streams: {} }, { id: "two", streams: {} }];
  S.ds = S.datasets[0]; S.pos = 0; S.ep = { cameras: { cam: { height: 4, width: 4 } } };
  Masks.data = {}; Masks.dirty.clear(); Masks.labels = [];
  sent.length = asked.length = 0; online = answer = true;
}
const where = () => (
  { ds: S.ds.id, pos: S.pos, unsaved: Masks.dirty.size, sent: [...sent], asked: asked.length });
(async () => {
  const out = {};
  reset(); edit(); await openEpisode(1); out.episode = where();
  reset(); edit(); await openDataset("two").catch(() => {}); out.dataset = where();
  reset(); edit(); online = answer = false; await openEpisode(1); out.stays = where();
  await openDataset("two"); out.stays_in = { ...where(), shown: nodes.dataset.value };
  answer = true; await openEpisode(1); out.goes = where();
  reset(); await openEpisode(1); out.nothing_to_save = where();
  console.log(JSON.stringify(out));
})();
"""


def _run(scenario: str) -> dict[str, Any]:
    static = resources.files("gripstream.review") / "static"
    app, start, _ = (static / "app.js").read_text("utf-8").rpartition("\ninit();")
    assert start
    script = "\n".join([PAGE, app, (static / "masks.js").read_text("utf-8"), scenario])
    done = subprocess.run(
        ["node", "-"], input=script, capture_output=True, encoding="utf-8", timeout=60
    )
    assert done.returncode == 0 and done.stdout, done.stderr[-2000:]
    return dict(json.loads(done.stdout))


def test_leaving_an_episode_saves_edited_masks_and_steps() -> None:
    out = _run(LEAVE)
    one = "/api/datasets/one/episodes/0"
    saved = [f"PUT {one}/steps", f"PUT {one}/masks"]
    then = [*saved, "GET /api/datasets/one/episodes/1"]
    assert out["episode"] == {"ds": "one", "pos": 1, "unsaved": 0, "sent": then, "asked": 0}
    # another dataset: the edits still go to the one they were made in
    assert out["dataset"]["ds"] == "two" and out["dataset"]["unsaved"] == 0
    assert out["dataset"]["sent"][:2] == saved
    # what cannot be saved is only given up if the user says so
    assert (out["stays"]["pos"], out["stays"]["unsaved"], out["stays"]["asked"]) == (0, 1, 1)
    assert (out["stays_in"]["ds"], out["stays_in"]["shown"]) == ("one", "one")
    assert (out["goes"]["pos"], out["goes"]["asked"]) == (1, 3)
    assert out["nothing_to_save"]["sent"] == ["GET /api/datasets/one/episodes/1"]
