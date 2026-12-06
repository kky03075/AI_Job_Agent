"""사용자 데이터 저장소 (SQLite).

테이블
- settings    : 취업 목표(profile), 보유 역량(skills) 등 단일 JSON 값
- experiences : 경험 라이브러리 (여러 개, 추가/수정/삭제)
- postings    : 분석했던 채용공고 기록 (다른 공고로 재분석할 때 다시 불러오기)
- stage_cache : Agent 단계별 결과 캐시 (입력이 같으면 AI를 다시 호출하지 않음)
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from schemas import Experience, PostingInput, Profile, Skills

EXP_FIELDS = ["title", "exp_type", "period", "description", "role", "skills",
              "problem_solving", "results", "highlights"]


class Storage:
    def __init__(self, db_path: Path | str):
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init()

    def _init(self) -> None:
        c = self._conn
        c.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        c.execute(f"""CREATE TABLE IF NOT EXISTS experiences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {', '.join(f'{f} TEXT NOT NULL DEFAULT ""' for f in EXP_FIELDS)},
            created_at TEXT, updated_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS postings (
            id INTEGER PRIMARY KEY AUTOINCREMENT, company TEXT, job_title TEXT,
            data TEXT NOT NULL, created_at TEXT)""")
        c.execute("""CREATE TABLE IF NOT EXISTS stage_cache (
            input_hash TEXT PRIMARY KEY, stage TEXT, result TEXT NOT NULL, created_at TEXT)""")
        c.commit()

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    # -- settings ---------------------------------------------------------
    def _get_setting(self, key: str) -> dict:
        row = self._conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else {}

    def _set_setting(self, key: str, value: dict) -> None:
        self._conn.execute("INSERT OR REPLACE INTO settings(key, value) VALUES(?, ?)",
                           (key, json.dumps(value, ensure_ascii=False)))
        self._conn.commit()

    # 범용 키-값 (기업별 합격선, 직접 입력한 인재상, 뉴스 등)
    def get_kv(self, key: str, default=None):
        v = self._get_setting(key)
        return v if v else (default if default is not None else {})

    def set_kv(self, key: str, value: dict) -> None:
        self._set_setting(key, value)

    def load_profile(self) -> Profile:
        return Profile(**self._get_setting("profile"))

    def save_profile(self, profile: Profile) -> None:
        self._set_setting("profile", profile.model_dump())

    def load_skills(self) -> Skills:
        return Skills(**self._get_setting("skills"))

    def save_skills(self, skills: Skills) -> None:
        self._set_setting("skills", skills.model_dump())

    def load_current_posting(self) -> PostingInput:
        return PostingInput(**self._get_setting("current_posting"))

    def save_current_posting(self, posting: PostingInput) -> None:
        self._set_setting("current_posting", posting.model_dump())

    # -- experiences ------------------------------------------------------
    def list_experiences(self) -> list[Experience]:
        rows = self._conn.execute("SELECT * FROM experiences ORDER BY id").fetchall()
        return [Experience(id=r["id"], **{f: r[f] for f in EXP_FIELDS}) for r in rows]

    def get_experience(self, exp_id: int) -> Experience | None:
        r = self._conn.execute("SELECT * FROM experiences WHERE id=?", (exp_id,)).fetchone()
        return Experience(id=r["id"], **{f: r[f] for f in EXP_FIELDS}) if r else None

    def add_experience(self, exp: Experience) -> int:
        data = exp.model_dump(include=set(EXP_FIELDS))
        now = self._now()
        cur = self._conn.execute(
            f"INSERT INTO experiences({', '.join(EXP_FIELDS)}, created_at, updated_at) "
            f"VALUES({', '.join('?' * len(EXP_FIELDS))}, ?, ?)",
            [data[f] for f in EXP_FIELDS] + [now, now])
        self._conn.commit()
        return int(cur.lastrowid)

    def update_experience(self, exp: Experience) -> None:
        if exp.id is None:
            raise ValueError("수정할 경험의 id가 없습니다.")
        data = exp.model_dump(include=set(EXP_FIELDS))
        self._conn.execute(
            f"UPDATE experiences SET {', '.join(f'{f}=?' for f in EXP_FIELDS)}, updated_at=? WHERE id=?",
            [data[f] for f in EXP_FIELDS] + [self._now(), exp.id])
        self._conn.commit()

    def delete_experience(self, exp_id: int) -> None:
        self._conn.execute("DELETE FROM experiences WHERE id=?", (exp_id,))
        self._conn.commit()

    # -- postings history -------------------------------------------------
    def save_posting_history(self, posting: PostingInput) -> None:
        data = json.dumps(posting.model_dump(), ensure_ascii=False)
        # 같은 내용이 이미 있으면 중복 저장하지 않음
        if self._conn.execute("SELECT 1 FROM postings WHERE data=?", (data,)).fetchone():
            return
        self._conn.execute("INSERT INTO postings(company, job_title, data, created_at) VALUES(?,?,?,?)",
                           (posting.company, posting.job_title, data, self._now()))
        self._conn.commit()

    def list_posting_history(self) -> list[tuple[int, str, PostingInput]]:
        rows = self._conn.execute("SELECT * FROM postings ORDER BY id DESC LIMIT 20").fetchall()
        out = []
        for r in rows:
            label = f"{r['company'] or '(기업명 없음)'} / {r['job_title'] or '(직무 없음)'} · {r['created_at']}"
            out.append((r["id"], label, PostingInput(**json.loads(r["data"]))))
        return out

    # -- stage cache ------------------------------------------------------
    def cache_get(self, input_hash: str) -> dict | None:
        r = self._conn.execute("SELECT result FROM stage_cache WHERE input_hash=?", (input_hash,)).fetchone()
        return json.loads(r["result"]) if r else None

    def cache_put(self, input_hash: str, stage: str, result: dict) -> None:
        self._conn.execute("INSERT OR REPLACE INTO stage_cache VALUES(?,?,?,?)",
                           (input_hash, stage, json.dumps(result, ensure_ascii=False), self._now()))
        self._conn.commit()

    def cache_clear(self) -> None:
        self._conn.execute("DELETE FROM stage_cache")
        self._conn.commit()
