"use client";

import { useState } from "react";
import data from "../data/results.json";

const { labels, names, results, messages } = data;
const keys = Object.keys(names);
const splitNames = { test: "Synthetic test set", test_manual: "Hand-written test set" };
const pct = (x) => `${(x * 100).toFixed(1)}%`;
const ms = (x) => (x >= 1000 ? `${(x / 1000).toFixed(2)} s` : `${x.toFixed(0)} ms`);

export default function Page() {
  const splits = Object.keys(results);
  const [split, setSplit] = useState(splits[0]);
  const [label, setLabel] = useState("");
  const [errorsOnly, setErrorsOnly] = useState(false);

  const res = results[split];
  const best = Math.max(...keys.map((k) => res[k].accuracy));
  const rows = messages.filter(
    (m) =>
      m.split === split &&
      (!label || m.label === label) &&
      (!errorsOnly || keys.some((k) => m.preds[k] !== m.label)),
  );

  return (
    <main>
      <h1>When is a small specialised model better than a general LLM?</h1>
      <p className="lead">
        Routing Japanese mobile-carrier support messages into 8 categories. All predictions are
        precomputed; this page makes no API calls. Data is synthetic and its labels are not yet
        human-verified.{" "}
        <a href="https://github.com/MousJB/jp-telco-intent-finetune">Source code</a>
      </p>

      {splits.length > 1 && (
        <div className="tabs">
          {splits.map((s) => (
            <button key={s} aria-pressed={s === split} onClick={() => setSplit(s)}>
              {splitNames[s]}
            </button>
          ))}
        </div>
      )}

      <div className="scroll">
        <table className="results">
          <thead>
            <tr>
              <th>Approach</th>
              <th>Accuracy</th>
              <th>Macro F1</th>
              <th>Cost / 1,000 msgs</th>
              <th>Latency p50</th>
              <th>Latency p95</th>
            </tr>
          </thead>
          <tbody>
            {keys.map((k) => (
              <tr key={k}>
                <th>{names[k]}</th>
                <td className={res[k].accuracy === best ? "best" : ""}>{pct(res[k].accuracy)}</td>
                <td>{res[k].macro_f1.toFixed(3)}</td>
                <td>¥{res[k].cost_jpy_per_1000.toFixed(2)}</td>
                <td>{ms(res[k].latency_p50_ms)}</td>
                <td>{ms(res[k].latency_p95_ms)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">
        n = {res[keys[0]].n}. Local models have no per-call fee (hardware not included). LLM latency was
        measured sequentially (one request after another), end to end through the OpenRouter API,
        from Japan, network included.
      </p>

      <h2>Test messages</h2>
      <div className="filters">
        <label>
          Category{" "}
          <select value={label} onChange={(e) => setLabel(e.target.value)}>
            <option value="">All</option>
            {labels.map((l) => (
              <option key={l}>{l}</option>
            ))}
          </select>
        </label>
        <label>
          <input type="checkbox" checked={errorsOnly} onChange={(e) => setErrorsOnly(e.target.checked)} />{" "}
          Only messages with at least one error
        </label>
        <span>{rows.length} messages</span>
      </div>

      <div className="scroll">
        <table className="messages">
          <thead>
            <tr>
              <th>Message</th>
              <th>True label</th>
              {keys.map((k) => (
                <th key={k}>{names[k]}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((m) => (
              <tr key={m.text}>
                <td lang="ja" className="text">{m.text}</td>
                <td lang="ja">{m.label}</td>
                {keys.map((k) => {
                  const wrong = m.preds[k] !== m.label;
                  return (
                    <td lang="ja" key={k} className={wrong ? "wrong" : ""}>
                      {wrong ? "✗ " : ""}
                      {m.preds[k]}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </main>
  );
}
