/**
 * Cut the user's own text into pieces for the heat-strip: each passage the model scored becomes a coloured
 * segment, and the whitespace between passages stays plain. The server only sends offsets, never the text.
 */
export function buildSegments(text, passages) {
  const segments = [];
  let cursor = 0;
  passages.forEach((p, i) => {
    if (p.start > cursor) segments.push({ text: text.slice(cursor, p.start), probability: null, index: null });
    segments.push({ text: text.slice(p.start, p.end), probability: p.probability_ai, index: i + 1 });
    cursor = p.end;
  });
  if (cursor < text.length) segments.push({ text: text.slice(cursor), probability: null, index: null });
  return segments.length ? segments : [{ text, probability: null, index: null }];
}
