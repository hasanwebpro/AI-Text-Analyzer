/** Chapter 2 of "How it works". ML STEP 2 (features): the 18 measurements, grouped in families, with formulas. */

import { Disclosure } from "../../components/ui.jsx";
import Measurements from "../../results/Measurements.jsx";
import Chapter from "../Chapter.jsx";

export default function FeaturesChapter({ report }) {
  const byName = Object.fromEntries(report.features.map((f) => [f.name, f]));
  const families = report.feature_families ?? [{ key: "all", label: "Measurements", features: report.features.map((f) => f.name) }];
  const n = report.features.length;
  return (
    <Chapter
      id="features" number={2} title={`${n} things measured in every passage`}
      takeaway={`Each passage becomes ${n} numbers in ${families.length} families. Statistics can then summarise, compare and model them.`}
    >
      {families.map((family) => (
        <div key={family.key} className="family-block">
          <h4 className="family-name">{family.label}</h4>
          <ul className="fgrid">
            {family.features.filter((name) => byName[name]).map((name) => {
              const f = byName[name];
              return (
                <li key={name}>
                  <h4>{f.label}</h4>
                  <p className="fgrid-unit">{f.unit}</p>
                  <p>{f.idea}</p>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
      <Disclosure summary="How each one is calculated">
        <div className="table-scroll">
          <table className="data compact">
            <thead><tr><th scope="col">Measurement</th><th scope="col">Formula</th></tr></thead>
            <tbody>
              {report.features.map((f) => (
                <tr key={f.name}><th scope="row">{f.label}</th><td>{f.formula}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </Disclosure>
    </Chapter>
  );
}
