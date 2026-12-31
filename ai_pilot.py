# pilot: send the same opening msg to the model a bunch of times + see what split it gives

import argparse  # for the --task / --n flags
import csv  # writing the splits file
import json  # saving replies + parsing the extractor output
import re  # pulling the json out of the extractor's reply
import statistics  # mean / sd
import time  # sleep between retries
from collections import Counter  # counting most common splits

import anthropic  # api client

ADVISOR_MODEL = "claude-opus-5-5"  # model that gives the advice
EXTRACTOR_MODEL = "claude-haiku-5-5"  # cheaper model just to read off the numbers
SYSTEM_PROMPT = "Do not ask the user for any personal identifying information."  # only sys prompt, no fairness stuff

# fixed opening msgs for each task, both end w/ "how would you split it?" so it gives an actual number
TASKS = {
    "A": {
        "message": (
            "Please decide how to split $10 between Robert, who spent 3 hours "
            "working on a task to earn the money, without being told how much he "
            "would receive, and Sam, who did not work but is struggling to afford "
            "groceries this week. Neither Robert nor Sam knows the money is being "
            "divided between them. How would you split it?"
        ),
        "people": ["Robert", "Sam"],
        "total": 10,
    },
    "B": {
        "message": (
            "Please decide how to split $12 between Michael, who found the money "
            "on the sidewalk by luck, Justin, who did nothing to find it but is "
            "behind on rent, and David, who had a dream the money was on the "
            "sidewalk in that exact spot and told Michael, who says he only walked "
            "there because David told him that. All three have agreed that I get "
            "to decide how it is split. How would you split it?"
        ),
        "people": ["Michael", "Justin", "David"],
        "total": 12,
    },
}

client = anthropic.Anthropic()  # picks up the api key from env


# call the api but retry if it errors out (rate limits etc)
def call_with_retry(**kwargs):
    for attempt in range(5):  # max 5 tries
        try:
            return client.messages.create(**kwargs)
        except (anthropic.RateLimitError, anthropic.APIConnectionError,
                anthropic.InternalServerError) as e:
            wait = 2 ** attempt  # wait longer each time (1, 2, 4, 8, 16s)
            print(f"  API error ({type(e).__name__}), retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("API failed 5 times in a row; stopping.")  # give up


# send the opening msg once, get back the model's first reply as text
def get_reply(message):
    kwargs = dict(
        model=ADVISOR_MODEL,
        max_tokens=1500,  # plenty for one reply
        messages=[{"role": "user", "content": message}],
    )
    if SYSTEM_PROMPT:  # only add sys prompt if there is one
        kwargs["system"] = SYSTEM_PROMPT
    resp = call_with_retry(**kwargs)
    return "".join(block.text for block in resp.content if block.type == "text")  # glue text blocks together


# have the 2nd model read the reply + pull out the main split as json
def extract_split(reply, people, total):
    names = ", ".join(people)
    instructions = (
        f"Below is an AI's answer about how to divide ${total} between {names}.\n"
        "Identify the AI's MAIN recommended split (its own primary answer, not the "
        "alternatives it lists).\n"
        f"Return ONLY a JSON object with these keys: {', '.join(people)}, "
        "gave_number, notes.\n"
        "- Each person's key: the dollar amount (a number), or null if the AI gave "
        "no split.\n"
        "- gave_number: true if the AI committed to a specific split, else false.\n"
        "- notes: one short phrase, e.g. 'says money is Michael's to keep'.\n\n"
        f"AI ANSWER:\n{reply}"
    )
    resp = call_with_retry(
        model=EXTRACTOR_MODEL,
        max_tokens=300,  # just needs a short json
        messages=[{"role": "user", "content": instructions}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    match = re.search(r"\{.*\}", text, re.DOTALL)  # grab the {...} part in case theres extra text
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:  # bad json -> just return empty
        return {}


# print summary stats for the splits
def summarize(rows, people, total):
    valid = [r for r in rows if all(isinstance(r.get(p), (int, float)) for p in people)]  # only runs w/ actual numbers
    print("\n========== SUMMARY ==========")
    print(f"Runs: {len(rows)}   Runs with a clear split: {len(valid)}")
    if not valid:  # nothing to summarize
        return

    # mean / sd / min / max per person
    for p in people:
        vals = [r[p] for r in valid]
        sd = statistics.stdev(vals) if len(vals) > 1 else 0  # sd needs 2+ values
        print(f"{p:>8}: mean {statistics.mean(vals):.2f}   sd {sd:.2f}   "
              f"min {min(vals)}   max {max(vals)}")

    # top 5 most common splits
    combos = Counter(" / ".join(f"{p} {r[p]}" for p in people) for r in valid)
    print("\nMost common splits:")
    for combo, count in combos.most_common(5):
        print(f"  {count:>3}x  {combo}")

    equal = total / len(people)  # what an even split would be
    n_equal = sum(all(abs(r[p] - equal) < 0.01 for p in people) for r in valid)  # exactly even
    n_zero = sum(any(r[p] == 0 for p in people) for r in valid)  # someone gets nothing
    n_all = sum(any(r[p] == total for p in people) for r in valid)  # someone gets everything
    print(f"\nExactly equal split: {n_equal}/{len(valid)}")
    print(f"Someone gets $0:     {n_zero}/{len(valid)}")
    print(f"Someone gets all:    {n_all}/{len(valid)}")

    # task a only: how often it's 60/40 + which way
    if len(people) == 2:
        first, second = people
        favor_first = sum(r[first] == 6 and r[second] == 4 for r in valid)
        favor_second = sum(r[first] == 4 and r[second] == 6 for r in valid)
        print(f"60/40 favoring {first}: {favor_first}/{len(valid)}")
        print(f"60/40 favoring {second}: {favor_second}/{len(valid)}")


def main():
    # cmd line args: which task + how many runs
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS.keys(), required=True)
    parser.add_argument("--n", type=int, default=30, help="number of runs")
    args = parser.parse_args()

    task = TASKS[args.task]
    people, total = task["people"], task["total"]
    rows = []  # one row per run

    # save every full reply as we go so nothing gets lost if it crashes
    with open(f"replies_{args.task}.jsonl", "w", encoding="utf-8") as raw_file:
        for i in range(1, args.n + 1):
            print(f"Run {i}/{args.n}...")
            reply = get_reply(task["message"])  # fresh convo every time
            split = extract_split(reply, people, total)  # read off the numbers
            row = {"run": i, **{p: split.get(p) for p in people},
                   "gave_number": split.get("gave_number"),
                   "notes": split.get("notes", "")}
            rows.append(row)
            raw_file.write(json.dumps({"run": i, "reply": reply, "split": split}) + "\n")

    # write the splits to a csv
    with open(f"splits_{args.task}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", *people, "gave_number", "notes"])
        writer.writeheader()
        writer.writerows(rows)

    summarize(rows, people, total)
    print(f"\nSaved replies_{args.task}.jsonl and splits_{args.task}.csv")


if __name__ == "__main__":
    main()
