/**
 * "Out of N texts, how many…" version of Bayes' theorem. Counts are easier to grasp than probabilities.
 * This is only for drawing the picture: the posterior shown to the user comes from the API.
 */
export function naturalFrequencies({ pA, pFGivenA, pFGivenNotA }, total = 1000) {
  const ai = total * pA;
  const human = total - ai;
  const aiWithF = ai * pFGivenA;
  const humanWithF = human * pFGivenNotA;
  const withF = aiWithF + humanWithF;
  return {
    total,
    ai,
    human,
    aiWithF,
    aiWithoutF: ai - aiWithF,
    humanWithF,
    humanWithoutF: human - humanWithF,
    withF,
    aiShareOfF: withF === 0 ? null : aiWithF / withF,
  };
}
