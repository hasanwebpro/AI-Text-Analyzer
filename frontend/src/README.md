# Frontend code map

The page is one flow with three screens. Each folder has one job.

```
src/
├── App.jsx, main.jsx   start here: the app shell and the three screens
├── screens/            the three screens: InputScreen, ProcessingScreen, ResultsScreen
├── flow/               the state machine: input -> processing -> results (useAnalysisFlow.js)
├── results/            the parts of a result: verdict, gauge, highlighted text, evidence ledger, words, measurements
├── method/             "How it works": one file per chapter (data, features, compare, tests, Bayes, models, accuracy, limits)
├── charts/             hand-drawn SVG charts (box plots, distributions, ROC, calibration, effect grid)
├── components/         shared building blocks (header, callouts, spinner, colour key, error boundary, fold-away section)
├── lib/                small helpers with unit tests (formatting, chart maths, takeaway sentences, button ripple)
├── api/                talks to the Flask server (client.js) and shares the model report (ModelContext.jsx)
├── styles/             tokens.css (design tokens), material.css (components), layout.css (responsive), viz.css, motion.css
└── test/               shared test setup
```

## SOLID in this folder

- **Single Responsibility:** one component per file; logic that needs no screen lives in `lib/`.
- **Open/Closed:** a new chapter is a new file plus one line where it is listed; a new button gets the ripple
  just by using a button class.
- **Dependency Inversion:** components never call `fetch`; they use `api/client.js` and the `useModel()` hook.

## Material Design in this app

| Material idea | Where you see it | File |
|---|---|---|
| Colour roles | blue = human (primary), purple = AI (tertiary), each with a readable "on" colour | `styles/tokens.css` |
| Elevation | cards float a little; the top bar gets a shadow only after you scroll | `styles/material.css`, `components/Header.jsx` |
| Shape and type scale | the same corner sizes and text sizes everywhere | `styles/tokens.css` |
| Outlined text field | the label sits on the border of the text box and turns blue while you type | `screens/InputScreen.jsx` |
| Buttons | filled = main action, outlined = other action, text = quiet action, chips = examples | `styles/material.css` |
| State layers and ripple | a light tint on hover; a ripple from the exact point you press | `styles/material.css`, `lib/ripple.js` |
| Supporting pane | the passage list and its reasons beside the text on wide screens | `results/HighlightedText.jsx` |
| Progressive disclosure | the answer first, all the math behind one button | `screens/ResultsScreen.jsx` |
| Motion | screens "fade through", pieces rise in, bars grow, one soft shine; none with reduced motion | `styles/motion.css` |
