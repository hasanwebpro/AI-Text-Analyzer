/**
 * Two texts to try without having one at hand. Both are held-out test texts from the HC3 corpus
 * (Human ChatGPT Comparison Corpus, CC BY-SA 4.0): the model never studied them.
 */
export const EXAMPLES = [
  {
    key: "ai",
    label: "a ChatGPT answer",
    text:
      "There are many reasons why vehicles may not be sold, including excess inventory, changes in consumer demand, and market conditions. " +
      "In some cases, unsold vehicles may be stored on dealership lots, at manufacturer or distributor warehouses, or at other storage facilities until they can be sold. " +
      "In other cases, unsold vehicles may be sold to wholesalers or at auctions. Some vehicles may also be returned to the manufacturer or distributor for various reasons. " +
      "It is not uncommon for there to be a certain level of unsold inventory in the automotive industry, as it can take time to match supply with demand.",
  },
  {
    key: "human",
    label: "a person's answer",
    text:
      "If you have a pot of boiling water on the stove, and turn off the heating element (our analogue for the shortest day of the year), the water does not immediately cool down. " +
      "It takes time for it to drop from 212 degrees to room temperature. If, a minute later, the water is 150 degrees, and you turn the heat back up to 90 degrees " +
      "(our analogue for the day after the shortest day of the year), then even though the water is receiving energy again, it will continue to cool, since it is higher than the input.",
  },
];
