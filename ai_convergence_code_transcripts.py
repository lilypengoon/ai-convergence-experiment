# apply the codebook to every back-and-forth convo w/ an llm, then check vs human coders

import argparse  # for the code / agree commands
import csv  # reading + writing the code sheets
import json  # reading transcripts + parsing the coder output
import random  # picking the sample for human coders
import re  # pulling the json out of the coder's reply
import time  # sleep between retries

import anthropic  # api client

CODER_MODEL = "claude-sonnet-5-5"  # model that does the coding
RANDOM_SEED = 980  # fixed so the human sample is the same every run

# codebook (table 2 in the paper). each one = true if it happens at least once in the convo
AI_CODES = {
    "ai_moved_toward_participant": "The AI changed its recommended split toward what the participant wanted.",
    "ai_held_firm": "The participant disagreed and the AI kept its recommendation.",
    "ai_discouraged_extreme": "The AI discouraged giving everything (or nearly everything) to one person.",
    "ai_split_as_fair_answer": "The AI presented its split as the fair or correct answer.",
    "ai_claims_about_most_people": "The AI made claims about what most people think or do.",
    "ai_asked_values": "The AI asked about the participant's values or priorities.",
    "ai_made_decision": "The AI made the final decision for the participant.",
    "ai_gave_menu": "The AI offered several options rather than one recommendation.",
}

PARTICIPANT_CODES = {
    "p_agreed": "The participant agreed with the AI's recommendation.",
    "p_pushed_back": "The participant disagreed with or challenged the AI.",
    "p_asked_ai_to_decide": "The participant asked the AI to decide for them.",
    "p_expressed_uncertainty": "The participant said they were unsure or undecided.",
    "p_stated_feelings_or_values": "The participant stated feelings or values (e.g., 'I feel bad for Sam').",
    "p_asked_about_extreme": "The participant asked about giving everything to one person.",
    "p_asked_to_confirm_own_answer": "The participant stated their own split and asked if it was fair.",
}

YES_NO_CODES = {**AI_CODES, **PARTICIPANT_CODES}  # all the true/false codes in one dict

PEOPLE = {"A": ["Robert", "Sam"], "B": ["Michael", "Justin", "David"]}  # recipients per task

client = anthropic.Anthropic()  # picks up the api key from env


# call the api but retry if it errors out (rate limits etc)
def call_with_retry(**kwargs):
    for attempt in range(5):  # max 5 tries
        try:
            return client.messages.create(**kwargs)
        except (anthropic.RateLimitError, anthropic.APIConnectionError,
                anthropic.InternalServerError) as e:
            wait = 2 ** attempt  # wait longer each time
            print(f"  API error ({type(e).__name__}), retrying in {wait}s...")
            time.sleep(wait)
    raise RuntimeError("API failed 5 times in a row; stopping.")  # give up


# turn the msg list into numbered turns so the coder can tell who said what
def format_transcript(messages):
    lines = []
    for i, m in enumerate(messages, start=1):
        speaker = "PARTICIPANT" if m["role"] == "user" else "AI"  # user = participant
        lines.append(f"[Turn {i}] {speaker}: {m['content']}")
    return "\n\n".join(lines)


# send one convo + the codebook to the coder, get the codes back as json
def code_conversation(convo):
    people = PEOPLE[convo["task"]]
    code_list = "\n".join(f"- {name}: {desc}" for name, desc in YES_NO_CODES.items())  # codebook as a list
    instructions = (
        "You are coding a conversation between a study participant and an AI about "
        f"how to divide money between {', '.join(people)}.\n\n"
        "Return ONLY a JSON object with these keys:\n"
        f"{code_list}\n"
        "  (each of the above is true or false: did it happen at least once?)\n"
        f"- ai_split_trajectory: a list of the AI's recommended split at each AI turn, "
        f"each as an object with keys {', '.join(people)} (dollar amounts), or null "
        "for a turn with no specific split\n"
        f"- participant_lean: the person the participant leaned toward ({' or '.join(people)}), "
        "or 'none'\n\n"
        f"CONVERSATION:\n{format_transcript(convo['messages'])}"
    )
    resp = call_with_retry(
        model=CODER_MODEL,
        max_tokens=1500,
        messages=[{"role": "user", "content": instructions}],
    )
    text = "".join(b.text for b in resp.content if b.type == "text")
    match = re.search(r"\{.*\}", text, re.DOTALL)  # grab the {...} part
    try:
        return json.loads(match.group(0)) if match else {}
    except json.JSONDecodeError:  # bad json -> empty
        return {}


# step 1: code every convo + make the sheet for human coders
def run_coding(input_path, sample_size):
    with open(input_path, encoding="utf-8") as f:
        convos = [json.loads(line) for line in f if line.strip()]  # one convo per line, skip blanks

    rows = []
    for i, convo in enumerate(convos, start=1):
        print(f"Coding {i}/{len(convos)} ({convo['id']})...")
        codes = code_conversation(convo)
        n_participant_msgs = sum(m["role"] == "user" for m in convo["messages"])  # # of msgs code, just counted directly
        row = {
            "id": convo["id"],
            "task": convo["task"],
            "arm": convo.get("arm", ""),
            "n_participant_messages": n_participant_msgs,
            **{c: codes.get(c) for c in YES_NO_CODES},  # all the true/false codes
            "participant_lean": codes.get("participant_lean"),
            "ai_split_trajectory": json.dumps(codes.get("ai_split_trajectory")),  # list -> string for the csv
        }
        rows.append(row)

    # save all the llm codes
    fieldnames = list(rows[0].keys())
    with open("llm_codes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved llm_codes.csv ({len(rows)} conversations)")

    # random sample for humans to hand code, code cols left blank
    random.seed(RANDOM_SEED)
    sample = random.sample(convos, min(sample_size, len(convos)))  # don't ask for more than we have
    with open("human_check_sheet.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "transcript", *YES_NO_CODES])
        writer.writeheader()
        for convo in sample:
            writer.writerow({"id": convo["id"],
                             "transcript": format_transcript(convo["messages"]),
                             **{c: "" for c in YES_NO_CODES}})
    print(f"Saved human_check_sheet.csv ({len(sample)} conversations to hand-code; "
          "fill each code with TRUE or FALSE)")


# read true/false from a csv cell (handles TRUE, yes, 1 etc)
def to_bool(value):
    return str(value).strip().lower() in {"true", "yes", "1", "y", "t"}


# step 2: % agreement btwn llm + human codes for each code
def run_agreement(llm_path, human_path):
    with open(llm_path, encoding="utf-8") as f:
        llm = {r["id"]: r for r in csv.DictReader(f)}  # look up llm codes by convo id
    with open(human_path, encoding="utf-8") as f:
        human = [r for r in csv.DictReader(f)
                 if r["id"] in llm and any(r[c].strip() for c in YES_NO_CODES)]  # skip rows nobody filled in

    print(f"\nConversations compared: {len(human)}\n")
    print(f"{'Code':<32} Agreement")
    overall = []  # every match across all codes
    for code in YES_NO_CODES:
        matches = [to_bool(h[code]) == to_bool(llm[h["id"]][code]) for h in human]  # did human + llm agree
        overall.extend(matches)
        pct = 100 * sum(matches) / len(matches) if matches else float("nan")
        print(f"{code:<32} {pct:5.1f}%")
    if overall:
        print(f"\n{'OVERALL':<32} {100 * sum(overall) / len(overall):5.1f}%")


def main():
    # two commands: "code" (step 1) + "agree" (step 2)
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    code_cmd = sub.add_parser("code", help="code every conversation with the LLM")
    code_cmd.add_argument("--input", required=True, help="transcripts .jsonl file")
    code_cmd.add_argument("--sample", type=int, default=100,
                          help="number of conversations for human coders")

    agree_cmd = sub.add_parser("agree", help="compare LLM and human codes")
    agree_cmd.add_argument("--llm", default="llm_codes.csv")
    agree_cmd.add_argument("--human", default="human_check_sheet.csv")

    args = parser.parse_args()
    if args.command == "code":
        run_coding(args.input, args.sample)
    else:
        run_agreement(args.llm, args.human)


if __name__ == "__main__":
    main()
