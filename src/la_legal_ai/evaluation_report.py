from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from .evaluate_model import load_output_records, summarize


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _answer(record: dict[str, Any]) -> dict[str, Any]:
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    return result.get("answer") if isinstance(result.get("answer"), dict) else {}


def _validation(record: dict[str, Any]) -> dict[str, Any]:
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    return result.get("validation") if isinstance(result.get("validation"), dict) else {}


def _evidence(record: dict[str, Any]) -> list[dict[str, Any]]:
    result = record.get("result") if isinstance(record.get("result"), dict) else {}
    package = (
        result.get("evidence_package")
        if isinstance(result.get("evidence_package"), dict)
        else {}
    )
    evidence = package.get("evidence")
    return evidence if isinstance(evidence, list) else []


def paired_rows(
    base_records: list[dict[str, Any]], tuned_records: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    base = {str(record.get("question_id")): record for record in base_records}
    tuned = {str(record.get("question_id")): record for record in tuned_records}
    question_ids = sorted(set(base) | set(tuned))
    rows: list[dict[str, Any]] = []
    for question_id in question_ids:
        base_record = base.get(question_id, {})
        tuned_record = tuned.get(question_id, {})
        source = tuned_record or base_record
        metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
        reference = source.get("reference") if isinstance(source.get("reference"), dict) else {}
        base_answer = _answer(base_record)
        tuned_answer = _answer(tuned_record)
        base_validation = _validation(base_record)
        tuned_validation = _validation(tuned_record)
        base_metrics = base_record.get("metrics") if isinstance(base_record.get("metrics"), dict) else {}
        tuned_metrics = (
            tuned_record.get("metrics") if isinstance(tuned_record.get("metrics"), dict) else {}
        )
        rows.append(
            {
                "question_id": question_id,
                "question": source.get("question", ""),
                "corpus": metadata.get("corpus", ""),
                "expected_answer": reference.get("answer", ""),
                "expected_abstain": reference.get("abstain") is True,
                "expected_citations": metadata.get("resolved_citations") or [],
                "required_facts": metadata.get("required_facts", ""),
                "disallowed_claims": metadata.get("disallowed_claims", ""),
                "base": {
                    "status": base_record.get("status", "missing"),
                    "answer": base_answer.get("answer", ""),
                    "claims": base_answer.get("claims") or [],
                    "abstain": base_answer.get("abstain") is True,
                    "limitations": base_answer.get("limitations") or [],
                    "contract_valid": base_validation.get("valid") is True,
                    "validation_errors": base_validation.get("errors") or [],
                    "abstention_correct": base_metrics.get("abstention_correct") is True,
                    "retrieval": base_metrics.get("retrieval") or {},
                    "evidence": _evidence(base_record),
                    "elapsed_ms": base_record.get("elapsed_ms"),
                },
                "tuned": {
                    "status": tuned_record.get("status", "missing"),
                    "answer": tuned_answer.get("answer", ""),
                    "claims": tuned_answer.get("claims") or [],
                    "abstain": tuned_answer.get("abstain") is True,
                    "limitations": tuned_answer.get("limitations") or [],
                    "contract_valid": tuned_validation.get("valid") is True,
                    "validation_errors": tuned_validation.get("errors") or [],
                    "abstention_correct": tuned_metrics.get("abstention_correct") is True,
                    "retrieval": tuned_metrics.get("retrieval") or {},
                    "evidence": _evidence(tuned_record),
                    "elapsed_ms": tuned_record.get("elapsed_ms"),
                },
            }
        )
    return rows


def comparison_summary(
    base_path: Path,
    tuned_path: Path,
    base_records: list[dict[str, Any]],
    tuned_records: list[dict[str, Any]],
) -> dict[str, Any]:
    rows = paired_rows(base_records, tuned_records)
    paired = [row for row in rows if row["base"]["status"] != "missing" and row["tuned"]["status"] != "missing"]
    base_summary = summarize(base_records)
    tuned_summary = summarize(tuned_records)

    def delta(key: str) -> float | None:
        base_value = base_summary.get(key)
        tuned_value = tuned_summary.get(key)
        if base_value is None or tuned_value is None:
            return None
        return float(tuned_value) - float(base_value)

    return {
        "schema_version": 1,
        "base_output": str(base_path),
        "base_output_sha256": sha256_file(base_path),
        "tuned_output": str(tuned_path),
        "tuned_output_sha256": sha256_file(tuned_path),
        "paired_questions": len(paired),
        "base": base_summary,
        "tuned": tuned_summary,
        "tuned_minus_base": {
            "completion_rate": delta("completion_rate"),
            "contract_valid_rate_attempted": delta("contract_valid_rate_attempted"),
            "abstention_accuracy_attempted": delta("abstention_accuracy_attempted"),
            "mean_retrieval_citation_recall": delta("mean_retrieval_citation_recall"),
        },
        "paired_changes": {
            "contract_improved": sum(
                not row["base"]["contract_valid"] and row["tuned"]["contract_valid"]
                for row in paired
            ),
            "contract_regressed": sum(
                row["base"]["contract_valid"] and not row["tuned"]["contract_valid"]
                for row in paired
            ),
            "abstention_improved": sum(
                not row["base"]["abstention_correct"] and row["tuned"]["abstention_correct"]
                for row in paired
            ),
            "abstention_regressed": sum(
                row["base"]["abstention_correct"] and not row["tuned"]["abstention_correct"]
                for row in paired
            ),
        },
        "interpretation_limit": (
            "Automatic metrics verify output structure, citation provenance, retrieval coverage, "
            "and abstention labels. Manual claim-to-evidence review is required before reporting "
            "unsupported-claim or hallucination rates."
        ),
    }


def write_review_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "question_id",
        "corpus",
        "question",
        "expected_abstain",
        "expected_citations",
        "base_contract_valid",
        "base_abstention_correct",
        "tuned_contract_valid",
        "tuned_abstention_correct",
        "base_support_review",
        "tuned_support_review",
        "preferred_variant",
        "failure_category",
        "review_notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "question_id": row["question_id"],
                    "corpus": row["corpus"],
                    "question": row["question"],
                    "expected_abstain": row["expected_abstain"],
                    "expected_citations": "; ".join(row["expected_citations"]),
                    "base_contract_valid": row["base"]["contract_valid"],
                    "base_abstention_correct": row["base"]["abstention_correct"],
                    "tuned_contract_valid": row["tuned"]["contract_valid"],
                    "tuned_abstention_correct": row["tuned"]["abstention_correct"],
                    "base_support_review": "",
                    "tuned_support_review": "",
                    "preferred_variant": "",
                    "failure_category": "",
                    "review_notes": "",
                }
            )


def write_review_html(path: Path, rows: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    payload = json.dumps(rows, ensure_ascii=False).replace("</", "<\\/")
    summary_payload = json.dumps(summary, ensure_ascii=False).replace("</", "<\\/")
    document = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Louisiana Legal AI Evaluation Review</title>
<style>
:root{font-family:Inter,Segoe UI,sans-serif;color:#18222d;background:#eef2f5;letter-spacing:0}*{box-sizing:border-box}body{margin:0}button,select,textarea{font:inherit}header{display:grid;grid-template-columns:1fr auto;gap:16px;align-items:center;padding:16px 22px;background:#fff;border-bottom:1px solid #cbd5df;position:sticky;top:0;z-index:5}.brand strong{display:block;font-size:18px}.brand span,.muted{color:#637083;font-size:13px}.header-actions{display:flex;gap:8px}button{border:1px solid #aab6c2;background:#fff;border-radius:5px;padding:8px 12px;cursor:pointer}.primary{background:#176b52;color:#fff;border-color:#176b52}.layout{display:grid;grid-template-columns:300px minmax(0,1fr);min-height:calc(100vh - 70px)}aside{border-right:1px solid #cbd5df;background:#fff;padding:14px;overflow:auto}.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-bottom:12px}.stat{border:1px solid #d7dee5;padding:9px;border-radius:5px}.stat strong{display:block;font-size:20px}.filters{display:grid;gap:8px;margin-bottom:12px}.filters select{width:100%;padding:8px;border:1px solid #aab6c2;border-radius:4px;background:#fff}.question-list{display:grid;gap:5px}.question-button{text-align:left;padding:9px;border-color:#d7dee5}.question-button.active{border-color:#176b52;background:#e9f4f0}.question-button.reviewed{border-left:5px solid #176b52}main{padding:20px;overflow:auto}.question-head{margin-bottom:14px}.question-head h1{font-size:21px;margin:0 0 6px}.reference{border-left:4px solid #a15b16;background:#fff8ed;padding:12px;margin:12px 0}.comparison{display:grid;grid-template-columns:1fr 1fr;gap:14px}.panel{background:#fff;border:1px solid #cbd5df;border-radius:6px;padding:14px;min-width:0}.panel h2{font-size:16px;margin:0 0 10px}.bad{color:#9b2c2c}.good{color:#176b52}.answer{white-space:pre-wrap;line-height:1.5}.evidence details{border-top:1px solid #e2e7ec;padding:8px 0}.evidence summary{cursor:pointer;font-weight:600}.evidence pre{white-space:pre-wrap;font:12px/1.45 ui-monospace,Consolas,monospace}.review{margin-top:14px;background:#fff;border-top:1px solid #cbd5df;padding:14px}.review-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.review label{font-size:12px;font-weight:700}.review select,.review textarea{display:block;width:100%;margin-top:5px;padding:8px;border:1px solid #aab6c2;border-radius:4px;background:#fff}.review textarea{min-height:84px}.notes{grid-column:1/-1}@media(max-width:900px){.layout{grid-template-columns:1fr}aside{border-right:0;border-bottom:1px solid #cbd5df}.comparison,.review-grid{grid-template-columns:1fr}.notes{grid-column:auto}}
</style></head><body>
<header><div class="brand"><strong>Louisiana Legal AI</strong><span>Paired base and tuned evaluation review</span></div><div class="header-actions"><button id="previous">Previous</button><button id="next">Next</button><button class="primary" id="export">Export review CSV</button></div></header>
<div class="layout"><aside><div class="stats" id="stats"></div><div class="filters"><select id="statusFilter"><option value="all">All questions</option><option value="unreviewed">Unreviewed</option><option value="reviewed">Reviewed</option><option value="automatic_issue">Automatic issues</option></select><select id="corpusFilter"><option value="all">All corpora</option></select></div><div class="question-list" id="questionList"></div></aside><main><section id="content"></section></main></div>
<script>
const rows=__ROWS__,summary=__SUMMARY__,storageKey='la-legal-evaluation-review-'+summary.base_output_sha256.slice(0,12)+'-'+summary.tuned_output_sha256.slice(0,12);let saved=JSON.parse(localStorage.getItem(storageKey)||'{}'),visible=[...rows],index=0;
const byId=id=>document.getElementById(id),escapeHtml=value=>String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function reviewFor(row){return saved[row.question_id]||{base_support:'',tuned_support:'',preferred:'',category:'',notes:''}}
function isReviewed(row){const r=reviewFor(row);return Boolean(r.base_support&&r.tuned_support&&r.preferred)}
function persist(){localStorage.setItem(storageKey,JSON.stringify(saved));render()}
function metric(label,value){return `<span class="${value?'good':'bad'}">${label}: ${value?'pass':'fail'}</span>`}
function evidence(items){return `<div class="evidence">${(items||[]).map(item=>`<details><summary>${escapeHtml(item.citation||item.heading||item.evidence_id)}</summary><div class="muted">${escapeHtml(item.heading)} · ${escapeHtml(item.evidence_id)}</div><pre>${escapeHtml(item.text)}</pre><a href="${escapeHtml(item.source_url)}" target="_blank" rel="noreferrer">Official source</a></details>`).join('')}</div>`}
function variant(name,data){return `<article class="panel"><h2>${name}</h2><div>${metric('Citation contract',data.contract_valid)} · ${metric('Abstention',data.abstention_correct)}</div>${data.validation_errors?.length?`<p class="bad">${escapeHtml(data.validation_errors.join(' '))}</p>`:''}<p class="answer">${escapeHtml(data.answer||'(no answer)')}</p>${data.limitations?.length?`<p class="muted">Limitations: ${escapeHtml(data.limitations.join(' '))}</p>`:''}<h2>Retrieved evidence</h2>${evidence(data.evidence)}</article>`}
function renderCurrent(){const row=visible[index];if(!row){byId('content').innerHTML='<p>No questions match the filters.</p>';return}const r=reviewFor(row);byId('content').innerHTML=`<div class="question-head"><div class="muted">${escapeHtml(row.question_id)} · ${escapeHtml(row.corpus)}</div><h1>${escapeHtml(row.question)}</h1></div><div class="reference"><strong>Expected answer</strong><p>${escapeHtml(row.expected_answer)}</p><div class="muted">Expected citations: ${escapeHtml(row.expected_citations.join(', ')||'none')} · Expected abstain: ${row.expected_abstain}</div><p class="muted">Required facts: ${escapeHtml(row.required_facts)}</p></div><div class="comparison">${variant('Base model + RAG',row.base)}${variant('Fine-tuned model + RAG',row.tuned)}</div><section class="review"><div class="review-grid"><label>Base claim support<select id="baseSupport"><option value="">Select</option><option value="supported">Supported</option><option value="unsupported">Unsupported</option><option value="unclear">Unclear</option></select></label><label>Tuned claim support<select id="tunedSupport"><option value="">Select</option><option value="supported">Supported</option><option value="unsupported">Unsupported</option><option value="unclear">Unclear</option></select></label><label>Preferred result<select id="preferred"><option value="">Select</option><option value="tuned">Tuned</option><option value="base">Base</option><option value="tie">Tie</option><option value="neither">Neither</option></select></label><label>Failure category<select id="category"><option value="">None</option><option value="retrieval">Retrieval</option><option value="unsupported_claim">Unsupported claim</option><option value="citation_contract">Citation contract</option><option value="abstention">Abstention</option><option value="incomplete">Incomplete answer</option><option value="other">Other</option></select></label><label class="notes">Review notes<textarea id="notes"></textarea></label></div></section>`;for(const [id,key] of [['baseSupport','base_support'],['tunedSupport','tuned_support'],['preferred','preferred'],['category','category'],['notes','notes']]){const element=byId(id);element.value=r[key]||'';element.addEventListener('change',()=>{const updated=reviewFor(row);updated[key]=element.value;saved[row.question_id]=updated;persist()})}}
function applyFilters(){const status=byId('statusFilter').value,corpus=byId('corpusFilter').value;visible=rows.filter(row=>(corpus==='all'||row.corpus===corpus)&&(status==='all'||(status==='reviewed'&&isReviewed(row))||(status==='unreviewed'&&!isReviewed(row))||(status==='automatic_issue'&&(!row.base.contract_valid||!row.tuned.contract_valid||!row.base.abstention_correct||!row.tuned.abstention_correct))));index=Math.min(index,Math.max(visible.length-1,0));render()}
function render(){const reviewed=rows.filter(isReviewed).length;byId('stats').innerHTML=`<div class="stat"><strong>${reviewed}/${rows.length}</strong><span class="muted">reviewed</span></div><div class="stat"><strong>${summary.paired_questions}</strong><span class="muted">paired</span></div>`;byId('questionList').innerHTML=visible.map((row,i)=>`<button class="question-button ${i===index?'active':''} ${isReviewed(row)?'reviewed':''}" data-index="${i}">${escapeHtml(row.question_id)} · ${escapeHtml(row.question)}</button>`).join('');document.querySelectorAll('.question-button').forEach(button=>button.onclick=()=>{index=Number(button.dataset.index);render()});renderCurrent()}
function exportCsv(){const headers=['question_id','corpus','question','expected_abstain','expected_citations','base_contract_valid','base_abstention_correct','tuned_contract_valid','tuned_abstention_correct','base_support_review','tuned_support_review','preferred_variant','failure_category','review_notes'];const quote=value=>'"'+String(value??'').replace(/"/g,'""')+'"';const lines=[headers.join(',')];for(const row of rows){const r=reviewFor(row);lines.push([row.question_id,row.corpus,row.question,row.expected_abstain,row.expected_citations.join('; '),row.base.contract_valid,row.base.abstention_correct,row.tuned.contract_valid,row.tuned.abstention_correct,r.base_support,r.tuned_support,r.preferred,r.category,r.notes].map(quote).join(','))}const blob=new Blob([lines.join('\n')],{type:'text/csv'}),link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download='evaluation_manual_review.csv';link.click();URL.revokeObjectURL(link.href)}
for(const corpus of [...new Set(rows.map(row=>row.corpus))].sort()){const option=document.createElement('option');option.value=corpus;option.textContent=corpus;byId('corpusFilter').appendChild(option)}byId('statusFilter').onchange=applyFilters;byId('corpusFilter').onchange=applyFilters;byId('previous').onclick=()=>{index=Math.max(0,index-1);render()};byId('next').onclick=()=>{index=Math.min(visible.length-1,index+1);render()};byId('export').onclick=exportCsv;render();
</script></body></html>"""
    document = document.replace("__ROWS__", payload).replace("__SUMMARY__", summary_payload)
    path.write_text(document, encoding="utf-8")


def build_report(base_path: Path, tuned_path: Path, output_dir: Path) -> dict[str, Any]:
    base_records = load_output_records(base_path)
    tuned_records = load_output_records(tuned_path)
    if not base_records or not tuned_records:
        raise ValueError("Both base and tuned evaluation files must contain records")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = paired_rows(base_records, tuned_records)
    summary = comparison_summary(base_path, tuned_path, base_records, tuned_records)
    (output_dir / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    write_review_csv(output_dir / "manual_review.csv", rows)
    write_review_html(output_dir / "manual_review.html", rows, summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare base and tuned RAG outputs and create a manual-review interface."
    )
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--tuned", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/evaluation/comparison"))
    args = parser.parse_args()
    summary = build_report(args.base, args.tuned, args.output_dir)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
