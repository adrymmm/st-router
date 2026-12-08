import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar
from contextlib import redirect_stdout
import io
from itertools import combinations
import re
import json
import time
from time import sleep
from pathlib import Path
from tqdm.auto import tqdm

VALID_SET = {
    "cd", "ls", "ll", "pwd", "exit", "cat", "cp", "head", "find", "chmod", "nano", "man",
    "ssh", "ssh-add", "scp", "wget", "curl", "ip", "open", "passwd",
    "nmap", "sqlmap", "msfconsole", "john", "fcrackzip", "python", "python3",
    "clear", "ping", "sh", "nc", "service", "ss", "sftp", "touch", "less", "git",
    "history", "test", "ifconfig", "ssh-copy-id", "msfvenom", "python2", "unzip", "dpkg",
    # added 7 Dec (1,000-row sample)
    "vim", "su", "netstat", "mv", "apt", "apt-get", "rm", "top", "hostname", "arp", "telnet",
    "echo", "whoami", "more", "host", "openssl", "locate", "systemctl", "traceroute", "lsof",
    "egrep", "dir", "micro", "sha512sum", "ssh-keygen",
    "nikto", "zenmap", "searchsploit", "msfdb", "msfcli", "unshadow", "arp-scan", "masscan",
    "tshark", "wireshark", "commix", "golismero", "filezilla",
    "./ssh2john.py", "./CVE_2019_15107", "./webmin.sh", "/usr/share/john/ssh2john.py",
}
TYPO = {
    "mfsconsole": "msfconsole",
    "ipconfig": "ifconfig",
    "ccd": "cd",
    "/ls": "ls",
    # added 7 Dec
    "namp": "nmap",
    "npam": "nmap",
    "fcrakzip": "fcrackzip",
    "msfconsle": "msfconsole",
    "~msfconsole": "msfconsole",
    "cdcd": "cd",
    "cd/": "cd /",
    "sudot": "sudo",
}
INTENT = {
    "metasploit": "msfconsole",
    "msf5": "msfconsole",
    "Downloads": "cd Downloads",
    "/opt/level-5": "cd /opt/level-5",
    "script.py": "./script.py",
    "sshjohn.py": "./sshjohn.py",
    "msf": "msfconsole",
    "/opt/metasploit-framework/bin/msfconsole": "msfconsole",
    # added 7 Dec
    "ssh2john.py": "./ssh2john.py",
}

CORRECTIONS = {**TYPO, **INTENT}
def apply_label(row: pd.Series) -> str:
    if row["first"] in VALID_SET:
        return "valid"
    if row["first"] in TYPO:
        return "typo"
    if row["first"] in INTENT:
        return "intent"
    return "non_command"


def apply_target(row: pd.Series):
    if row["label"] == "valid":
        return row["actual"]
    if row["label"] == "non_command":
        return None
    return row["actual"].replace(row["first"], CORRECTIONS[row["first"]], 1)


def label_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Strips actual, extracts the command name (ignoring a leading sudo), and adds label and target columns."""
    df = df.copy()
    df["actual"] = df["actual"].str.strip()
    df["first"] = df["actual"].str.replace(r"^sudo\s+", "", regex=True).str.split().str[0]
    # TODO: add custom set params to label passed through args=
    df["label"] = df.apply(apply_label, axis=1)
    df["target"] = df.apply(apply_target, axis=1)
    return df


def command_name(s: pd.Series) -> pd.Series:
    return s.str.strip().str.replace(r"^sudo\s+", "", regex=True).str.split().str[0]

def build_prefix(s: pd.Series) -> pd.DataFrame:
    parts = s.str.extract(r"^(?P<sudo>sudo\s+)?(?P<cmd>\S+)\s*(?P<rest>.*)")
    parts["sudo"] = parts["sudo"].fillna("")
    parts["prefix"] = parts["sudo"] + parts["cmd"] + " "
    return parts[["prefix", "rest"]]


def score(pred: pd.Series, target: pd.Series):
    """Score by matching on the full string and on the command name, returning both boolean series"""
    pred = pred.str.strip()
    target = target.str.strip()
    s1 = command_name(pred)
    s2 = command_name(target)
    exact = pred == target
    cmd_match = s1 == s2
    return (exact, cmd_match)


def run_mcnemar(a: pd.Series, b: pd.Series, label: str = "", name_a: str = "model", name_b: str = "baseline",
                verbose: bool = True) -> dict:
    """2x2 counts and exact McNemar p-value for two paired boolean series."""
    c = {"both": int((a & b).sum()), "only_a": int((a & ~b).sum()),
         "only_b": int((~a & b).sum()), "neither": int((~a & ~b).sum())}
    c["p"] = mcnemar([[c["both"], c["only_a"]], [c["only_b"], c["neither"]]], exact=True).pvalue
    if verbose:
        print(f"{label}: both right={c['both']}, only {name_a}={c['only_a']}, only {name_b}={c['only_b']}, "
              f"both wrong={c['neither']}, p={c['p']:.3f}")
    return c


def clustered_diff(a: pd.Series, b: pd.Series, groups: pd.Series) -> dict:
    """Difference in accuracy (a - b) with a cluster-robust SE: OLS of d = a - b on a constant,
    clustered by `groups` (e.g. user). Returns diff, se, 95% CI and p-value."""
    d = a.astype(int) - b.astype(int)
    res = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(groups)[0]})
    lo, hi = res.conf_int()[0]
    return {"diff": res.params[0], "se": res.bse[0], "ci_low": lo, "ci_high": hi, "p_cluster": res.pvalues[0]}


def evaluate_empty(files: dict, df: pd.DataFrame):
    """Empty-buffer mode. df: scoring rows with `target`, `prev_1` (baseline) and `unique_key` (cluster).
    Returns (summary, tests)."""
    # load predictions: drop errors/blocks, keep last row per idx, align to df
    preds = pd.DataFrame(index=df.index)
    for arm, path in files.items():
        d = pd.read_json(path, lines=True).dropna(subset=["prediction"])
        preds[arm] = d.drop_duplicates("idx", keep="last").set_index("idx")["prediction"]
    print("Missing:", preds.isna().sum().to_dict())
    preds["baseline"] = df["prev_1"]

    # score: missing predictions count as misses
    scored = {}
    for arm in preds.columns:
        exact, cmd = score(preds[arm].fillna(""), df["target"])
        scored[arm] = pd.DataFrame({"exact": exact, "cmd": cmd})

    summary = pd.DataFrame({arm: s.mean() for arm, s in scored.items()}).T
    # 2x2 counts (where arms disagree) + clustered difference; McNemar's p is dropped because
    # rows are clustered by user, so p_cluster is the only p-value
    tests = pd.DataFrame([{"measure": m, "arm_a": a, "arm_b": b,
                           **run_mcnemar(scored[a][m], scored[b][m], verbose=False),
                           **clustered_diff(scored[a][m], scored[b][m], df["unique_key"])}
                          for m in summary.columns for a, b in combinations(scored, 2)])
    return summary, tests.drop(columns="p")


def evaluate_partial(files: dict, df: pd.DataFrame, bash: pd.DataFrame):
    """Partial mode. df: scoring rows with `target` and `prefix`; bash: full command data
    (sorted by user and time), used for the history-prefix baseline. Returns (summary, tests)."""
    preds = pd.DataFrame(index=df.index)
    for arm, path in files.items():
        d = pd.read_json(path, lines=True).dropna(subset=["prediction"])
        preds[arm] = d.drop_duplicates("idx", keep="last").set_index("idx")["prediction"]
    print("Missing:", preds.isna().sum().to_dict())

    def history_match(i):
        """Most recent earlier command by the same user that starts with the prefix; None if none."""
        user = bash.at[i, "unique_key"]
        ts = bash.at[i, "timestamp"]
        prefix = df.at[i, "prefix"]
        earlier = bash[(bash["unique_key"] == user) & (bash["timestamp"] < ts)]
        hits = earlier[earlier["cmd"].str.startswith(prefix)]
        if hits.empty:
            return None
        return hits["cmd"].iloc[-1].strip()

    preds["baseline"] = [history_match(i) for i in df.index]

    def first_arg(s):
        """First token after the prefix; None if s doesn't start with the prefix."""
        out = []
        for text, pre in zip(s, df["prefix"]):
            rest = text[len(pre):].split() if text.startswith(pre) else []
            out.append(rest[0] if rest else None)
        return pd.Series(out, index=df.index, dtype=object)

    target = df["target"].str.strip()
    target_arg = first_arg(target)
    scored = {}
    for arm in preds.columns:
        pred = preds[arm].fillna("").str.strip()
        arg = first_arg(pred)
        scored[arm] = pd.DataFrame({
            "exact": pred == target,
            "first_arg": arg.notna() & (arg == target_arg),
            "on_prefix": pd.Series([p.startswith(x) for p, x in zip(pred, df["prefix"])], index=df.index),
        })

    summary = pd.DataFrame({arm: s.mean() for arm, s in scored.items()}).T
    tests = pd.DataFrame([{"measure": m, "arm_a": a, "arm_b": b,
                           **run_mcnemar(scored[a][m], scored[b][m], verbose=False)}
                          for m in summary.columns for a, b in combinations(scored, 2)])
    return summary, tests


def evaluate_nl(files: dict, df: pd.DataFrame, icalfa_path: str | Path | None = None):
    """Natural-language mode. df: scoring rows with `cmd` and `cmd2`. Exact and command name
    against either reference; IC-ALFA from the shared scores file if given (unscored = 0).
    Returns (summary, tests)."""
    preds = pd.DataFrame(index=df.index)
    for arm, path in files.items():
        d = pd.read_json(path, lines=True).dropna(subset=["prediction"])
        preds[arm] = d.drop_duplicates("idx", keep="last").set_index("idx")["prediction"]
    print("Missing:", preds.isna().sum().to_dict())

    if icalfa_path is not None:
        ic = pd.read_json(icalfa_path, lines=True).dropna(subset=["score"])
        ic = ic.drop_duplicates(["idx", "command"], keep="last").set_index(["idx", "command"])["score"]

    cmd, cmd2 = df["cmd"].str.strip(), df["cmd2"].str.strip()
    scored = {}
    for arm in preds.columns:
        pred = preds[arm].fillna("").str.strip()
        name = command_name(pred)
        s = pd.DataFrame({
            "exact": (pred == cmd) | (pred == cmd2),
            "cmd": ((name == command_name(cmd)) | (name == command_name(cmd2))).fillna(False).astype(bool),
        })
        if icalfa_path is not None:
            looked_up = ic.reindex(pd.MultiIndex.from_arrays([df.index, pred])).to_numpy()
            s["icalfa"] = pd.Series(looked_up, index=df.index).fillna(0) == 1
        scored[arm] = s

    summary = pd.DataFrame({arm: s.mean() for arm, s in scored.items()}).T
    tests = pd.DataFrame([{"measure": m, "arm_a": a, "arm_b": b,
                           **run_mcnemar(scored[a][m], scored[b][m], verbose=False)}
                          for m in summary.columns for a, b in combinations(scored, 2)])
    return summary, tests


def run_icalfa(df: pd.DataFrame, out_path: str | Path, sleep_s: float, eval_mode: str, eval_param: str) -> None:
    from icalfa import submit_command  # imported here so other modes don't load icalfa
    out_path = Path(out_path)
    done = set()
    if out_path.exists():
        with open(out_path) as f:
            done = {(r["idx"], r["command"]) for r in map(json.loads, f) if "error" not in r}
    with open(out_path, "a") as f:
        for _, row in tqdm(df.iterrows(), total=len(df)):
            idx = int(row["idx"])
            command = row["command"]
            if (idx, command) in done:
                continue
            sleep(sleep_s)
            t0 = time.perf_counter()
            # create buffer for stdout and capture
            buf = io.StringIO()
            with redirect_stdout(buf):
                score = submit_command(idx, command, eval_mode=eval_mode, eval_param=eval_param)
            latency_s = time.perf_counter() - t0
            out = buf.getvalue()
            rec = { "idx": idx,
                    "command": command,
                    "eval_mode": eval_mode,
                    "eval_param": eval_param,
                    "latency_s": latency_s,}
            if "Error results in score of zero" in out:
                rec["error"] = out
                tqdm.write(f"row {idx} failed")
            else:
                rec["score"] = score
            f.write(json.dumps(rec) + "\n")
            f.flush()
