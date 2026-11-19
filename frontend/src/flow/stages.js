/** What really happens to a text, in order. The processing screen walks through these; the timings shown at the end are measured on the server. */
export const READ_STAGE = {
  key: "read",
  title: "Reading your file",
  text: "The text is pulled out of the PDF or Word file, in memory. Nothing is saved.",
};

/** The stages of scoring a text. `featureCount` and `passageWords` come from the trained model, so the words match what is measured. */
export function analysisStages(featureCount = 18, passageWords = 40) {
  return [
    {
      key: "passages",
      title: "Cutting the text into passages",
      text: `Long texts are split into passages of about ${passageWords} words, so length can't tilt the score.`,
      timing: "passages",
    },
    {
      key: "features",
      title: `Measuring ${featureCount} things`,
      text: `Sentence shape, word choice, specifics, voice and punctuation: every passage becomes ${featureCount} numbers.`,
      timing: "features",
    },
    {
      key: "compare",
      title: "Comparing with human and AI writing",
      text: "Each passage is scored against thousands of passages written by people and by AI.",
      timing: "evidence",
    },
    {
      key: "weigh",
      title: "Weighing the evidence",
      text: "The score is split fairly between the measurements, so you can see what moved it.",
    },
    {
      key: "calibrate",
      title: "Calibrating the probability",
      text: "The raw score is adjusted so that 80% really means about 80% of such texts were AI.",
      timing: "calibration",
    },
  ];
}

export const TIMING_LABELS = {
  passages: "Passages",
  features: "Measuring",
  evidence: "Comparing",
  calibration: "Calibrating",
};
