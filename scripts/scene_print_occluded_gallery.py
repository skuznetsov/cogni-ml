"""Build the offline occluded three-dress gallery from results.json."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

from scene_print_trio_gallery import PAGE, summarize, validate


def replace_once(page, old, new):
    """Fail loudly if the shared template changes underneath this extension."""
    if page.count(old) != 1:
        raise ValueError(f"Expected one shared template fragment: {old[:70]!r}")
    return page.replace(old, new, 1)


def validate_occlusion(data):
    validate(data)
    for key, case in data["cases"].items():
        if not isinstance(case.get("layout"), str):
            raise ValueError(f"{key}: expected a layout label")
        for field in ("clear", "opaque"):
            value = case.get(field)
            if not isinstance(value, str) or "\\" in value:
                raise ValueError(f"{key}.{field}: expected a relative path")
            path = PurePosixPath(value)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError(f"{key}.{field}: expected a relative path")


def opaque_twins(root, cases):
    """Find byte-identical opaque images with different recorded assignments."""
    hashes = {}
    for key, case in cases.items():
        path = root / case["opaque"]
        if path.is_file():
            digest = hashlib.sha256(path.read_bytes()).digest()
            hashes.setdefault(digest, []).append(key)
    return {
        key: [other for other in group if cases[other]["truth"] != cases[key]["truth"]]
        for group in hashes.values()
        for key in group
    }


def make_page():
    page = replace_once(PAGE, "__TITLE__", "Three dresses behind an occluder")
    page = replace_once(page, "Scene Lab 64 · Three dresses", "Scene Lab 65 · Occluded dresses")
    page = replace_once(page, "Scene Lab / 64", "Scene Lab / 65")
    page = replace_once(
        page,
        "Inspect top-to-skirt ownership across layouts and noise seeds. Each scene has three top anchors and three possible skirt positions. Select a top to compare its predicted partner with the reference.",
        "Compare top-to-skirt ownership with a partly hidden middle band. The probe receives the anchor positions and must infer partners without knowing their number.",
    )
    page = replace_once(
        page,
        '<label class="control">Method<select id="method"></select></label>',
        '<label class="control">Method<select id="method"></select></label>\n'
        '<label class="control">Image view<select id="view">'
        '<option value="partial">Partly obscured</option>'
        '<option value="clear">Clear ground truth</option>'
        '<option value="opaque">Fully obscured</option></select></label>',
    )
    page = replace_once(
        page,
        '<label class="toggle"><input id="anchors" type="checkbox" checked> Show anchor labels</label>',
        '<label class="toggle"><input id="anchors" type="checkbox" checked> Show anchor labels</label>\n'
        '<button type="button" id="nextTwin" hidden>Compare same obscured image</button>',
    )
    page = replace_once(
        page,
        '<span><i class="line"></i>Prediction</span>',
        '<span id="predlegend"><i class="line"></i>Prediction</span>',
    )
    page = replace_once(page, "Open original image ↗", "Open displayed image ↗")
    page = replace_once(
        page,
        "Select a top on the image or below to trace its predicted skirt. Reveal the reference when ready to compare.",
        "Select a top to trace its prediction in the partly obscured view. Reveal the reference to compare assignments.",
    )
    page = replace_once(
        page,
        "Each partial scene has one top without a skirt. Full scenes have three pairs. Clean paths and geometry are counted once per scene. Other rows repeat the same scenes at three noise seeds.",
        "Partial scenes have two skirts and a lone top. Full scenes have three skirts. Scores use the partly obscured images. Deterministic methods count once per scene. Other methods repeat scenes across noise seeds.",
    )
    page = replace_once(
        page,
        '<p id="detail" aria-live="polite"></p>',
        '<p id="detail" aria-live="polite"></p><button type="button" id="swap" hidden>Compare swapped skirts</button>'
        '<p id="pairInfo" hidden></p>',
    )
    start = page.index('  $("mode").textContent=')
    end = page.index('  $("layout").textContent=', start)
    page = (
        page[:start]
        + """  const view=$("view").value, c=data.cases[scene], pred=prediction(), truth=$("reveal").checked;
  const description=method==="visible"
    ? "Visible VAE path baseline."
    : method==="slope" ? "RGB positive control using the known curve equation. Both model rows show the same measurement."
    : method.startsWith("shift_") ? "Two passes. Subtract the score after widening the panel by 16 pixels on each side. The probe uses the other cut and the other seeds."
    : "Probe fitted on the other layout and two different seeds.";
  $("mode").textContent=description+" Predictions use only the partly obscured image. Anchor positions are supplied and the number of partners is unknown."+
    (fixed ? " This result does not depend on noise." : "")+
    (view==="clear" ? " Clear ground truth is shown for comparison only." :
     view==="opaque" ? " The band from y=176 to y=336 is fully hidden. Identical visible images can have different correct assignments, so ownership cannot be resolved from this view." :
     " The band from y=192 to y=320 is hidden.");
  const path=imagePath(view==="clear"?c.clear:view==="opaque"?c.opaque:c.frame);
  $("frame").src=path;$("original").href=path;
  $("anchors").disabled=view==="opaque";
  $("predlegend").hidden=view!=="partial";
  const twins=report.opaqueTwins[scene]||[];
  if(view==="opaque"&&twins.length){
    $("mode").textContent+=" This scene shares its exact obscured image with a scene whose reference assignment differs. Reveal the reference and compare the scenes.";
  }
  const swap=twins.find(key=>c.truth.includes(-1)&&data.cases[key].truth.indexOf(-1)===c.truth.indexOf(-1));
  $("swap").hidden=!truth||!swap||view==="opaque";
  $("swap").onclick=()=>{if(swap){scene=swap;render()}};
  const swaps=item.counts?.[method]?.swaps;
  $("pairInfo").hidden=view!=="partial"||!truth||!swaps;
  if(swaps)$("pairInfo").textContent="Across "+swaps.pairs+" paired comparisons, the score shifted toward the correct swap "+
    swaps.positive+" times. Given the two alternatives, it picked the right one in both images "+swaps.both+" times.";
  $("tops").style.display=view==="opaque"?"none":"";
  $("nextTwin").hidden=view!=="opaque"||!twins.length;
  $("nextTwin").onclick=()=>{if(twins.length){scene=twins[0];render()}};
"""
        + page[end:]
    )
    page = replace_once(
        page, "function draw(c,pred,showTruth){", "function drawPartial(c,pred,showTruth){"
    )
    page = replace_once(
        page,
        "function readout(c,pred,truth){",
        """function draw(c,pred,showTruth){
  const view=$("view").value;
  if(view==="opaque"){$("overlay").replaceChildren();return}
  drawPartial(c,view==="partial"?pred:undefined,showTruth);
}
function readout(c,pred,truth){
  const view=$("view").value;
  if(view!=="partial"){
    $("readout").replaceChildren();
    if(truth){
      const table=el("table","","readout");
      c.truth.forEach((t,i)=>{
        const row=el("tr","");row.append(el("td","T"+(i+1)),el("td",assignment(t)));table.append(row);
      });
      $("readout").append(table);
    }
    $("detail").textContent=view==="opaque"
      ? "No prediction is displayed for the fully obscured view. Reveal reference to inspect the recorded assignment."
      : "Clear ground truth is shown without predictions. Reveal reference to inspect the recorded assignment.";
    return;
  }""",
    )
    page = replace_once(
        page,
        '$("truthlegend").hidden=!truth;',
        '$("truthlegend").hidden=!truth||view==="opaque";',
    )
    page = replace_once(
        page,
        '$("nextMiss").hidden=!truth;',
        '$("nextMiss").hidden=!truth||view!=="partial";',
    )
    page = replace_once(
        page,
        '$("anchors").onchange=render;',
        '$("view").onchange=render;$("anchors").onchange=render;',
    )
    page = replace_once(
        page,
        '$("seed").disabled=Boolean(fixed);',
        'if(fixed){seed=String(data.seeds[0]);$("seed").value=seed}\n  $("seed").disabled=Boolean(fixed);',
    )
    page = replace_once(
        page, 'if("continuity" in data.models[model].methods)method="continuity";', ""
    )
    return page


def build(root):
    data = json.loads((root / "results.json").read_text())
    validate_occlusion(data)
    summary = summarize(data)
    for model, item in data["models"].items():
        for name, values in item.get("counts", {}).items():
            metrics = values.get("total", values)
            actual = summary[model][name]
            if actual["absent"] or any(
                actual[k] != metrics.get(k) for k in actual if k != "absent"
            ):
                raise ValueError(f"{model}/{name} inconsistent coverage or counts")
    report = json.dumps(
        {"data": data, "summaries": summary, "opaqueTwins": opaque_twins(root, data["cases"])},
        separators=(",", ":"),
        allow_nan=False,
    ).replace("<", "\\u003c")
    (root / "index.html").write_text(
        make_page().replace("__OTHER__", "").replace("__REPORT__", report)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing results.json and images")
    build(parser.parse_args().root)
