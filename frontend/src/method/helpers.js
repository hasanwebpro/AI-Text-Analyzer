/** Small helpers shared by the chapters of "How it works". */

export const labelsOf = (features) => Object.fromEntries(features.map((f) => [f.name, f.label]));
export const lower = (s) => s.toLowerCase();
export const meanDigits = (v) => (Math.abs(v) < 10 ? 2 : 1); // small values need the second decimal to show a difference
export const byEffect = (report) => [...report.features].sort((a, b) => Math.abs(report.hypothesis_tests[b.name].cohens_d) - Math.abs(report.hypothesis_tests[a.name].cohens_d));
