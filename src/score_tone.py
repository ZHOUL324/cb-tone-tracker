"""Score each FOMC statement from -2 (very dovish) to +2 (very hawkish) using an LLM.

Uses Google Gemini API (free tier) via its OpenAI-compatible endpoint.
Needs GEMINI_API_KEY in .env (get one at aistudio.google.com).
"""
import json
import os
import re
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()
client = OpenAI(
    api_key=os.environ["GEMINI_API_KEY"],
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)
MODEL = "gemini-3.5-flash-lite"   # keep the same model for every statement
PAUSE = 4                          # seconds between requests (free tier: 30 per minute)

IN = Path("data/fomc_statements.csv")
OUT = Path("data/tone_scores.csv")

PROMPT = """You are a macro strategist at a hedge fund. Read this FOMC policy statement and rate its monetary policy stance.

Score from -2 to +2 (decimals allowed):
-2 = very dovish (aggressive easing, strong bias to cut)
-1 = dovish
 0 = neutral / balanced
+1 = hawkish
+2 = very hawkish (aggressive tightening, strong bias to hike)

Base your judgement ONLY on the text: the rate decision, forward guidance, and the
assessment of inflation, growth and the labour market. Do not use any knowledge of
what happened after this statement.

Reply in JSON only: {"score": <number>, "reason": "<one sentence>"}

Statement:
"""


def clean(text):
    """Remove the page header and the voting list, keep the policy text."""
    if " Share " in text[:400]:
        text = text.split(" Share ", 1)[1]
    return text.split("Voting for")[0].strip()


def score(text, tries=4):
    for attempt in range(1, tries + 1):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                temperature=0,
                messages=[{"role": "user", "content": PROMPT + clean(text)}],
            )
            if isinstance(r, str):
                raise RuntimeError(f"Unexpected response: {r[:300]}")
            content = r.choices[0].message.content
            match = re.search(r"\{.*\}", content, re.DOTALL)   # pull the JSON out of the reply
            if not match:
                raise ValueError(f"No JSON in reply: {content[:200]}")
            result = json.loads(match.group())
            return float(result["score"]), result["reason"]
        except RateLimitError:
            raise  # daily limit reached: stop, don't keep retrying
        except Exception as e:
            if attempt == tries:
                raise
            print(f"  retry {attempt} ({type(e).__name__}: {str(e)[:100]})")
            time.sleep(10 * attempt)


def save_chart(df):
    Path("output").mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(df["date"], df["score"], width=25,
           color=["#c0392b" if s > 0 else "#2471a3" for s in df["score"]])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(f"FOMC statement tone ({MODEL}; + hawkish, - dovish)")
    ax.set_ylim(-2.2, 2.2)
    plt.tight_layout()
    plt.savefig("output/tone_timeline.png", dpi=120)
    plt.close(fig)
    print("Chart saved to output/tone_timeline.png")


def main():
    statements = pd.read_csv(IN, parse_dates=["date"])
    done = pd.read_csv(OUT, parse_dates=["date"]) if OUT.exists() else pd.DataFrame()
    done_dates = set(done["date"]) if len(done) else set()
    rows = done.to_dict("records")

    todo = statements[~statements["date"].isin(done_dates)]
    print(f"{len(done_dates)} already scored, {len(todo)} to go")

    for _, row in todo.iterrows():
        try:
            s, reason = score(row["text"])
        except RateLimitError:
            print("\nRate limit reached. Progress is saved - run the script again later.")
            break
        print(f"{row['date'].date()}  {s:+.1f}  {reason}")
        rows.append({"date": row["date"], "score": s, "reason": reason})
        pd.DataFrame(rows).to_csv(OUT, index=False)   # save after each one
        time.sleep(PAUSE)

    if not rows:
        return
    df = pd.DataFrame(rows).sort_values("date")
    df["surprise"] = df["score"].diff()               # change vs previous statement
    df.to_csv(OUT, index=False)
    print(f"\nSaved {len(df)} of {len(statements)} scores to {OUT}")
    save_chart(df)


if __name__ == "__main__":
    main()