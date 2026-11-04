"""시연용: 게시판에서 날짜 기준 가장 최근 공지 1건을 Spring 웹훅으로 전송.

이미 크롤된 공지는 로컬 메타만 쓰고, 없으면 상세만 크롤한다.
"""

from __future__ import annotations

import json
import os
import re
import threading
from datetime import datetime
from html import unescape as html_unescape
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests
import urllib3
from dotenv import load_dotenv

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

from ai_engine.notice_alert_store import (
    normalize_alert_item,
    save_new_notice_alerts,
    to_spring_notice_item,
)
from crawler.hoseo_spider import HoseoRealCrawler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "text"
LIST_LIMIT = 1

_crawl_lock = threading.Lock()

_VIEW_RE = re.compile(
    r"fn_viewData\('(\d+)'\)[^>]*>\s*([^<]+)",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"(20\d{2}-\d{2}-\d{2})")


def _log(msg: str) -> None:
    print(f"[demo-notice] {msg}", flush=True)


def _view_url(notice_id: str, board_action: str, category: str) -> str:
    return (
        f"https://www.hoseo.ac.kr/Home/BBSView.mbz?action={board_action}"
        f"&schCategorycode={category}&schIdx={notice_id}"
    )


def fetch_recent_board_notices(limit: int = LIST_LIMIT) -> List[Dict[str, str]]:
    """공지사항 기본 탭 1페이지. requests 실패 시 Selenium."""
    board = HoseoRealCrawler.DEFAULT_BOARD_ACTION
    cat = HoseoRealCrawler.DEFAULT_CATEGORY_CODE
    list_url = (
        f"https://www.hoseo.ac.kr/Home/BBSList.mbz?action={board}"
        f"&schCategorycode={cat}&pageIndex=1"
    )
    items = _parse_list_html(_fetch_list_html(list_url), board, cat, limit)
    if items:
        return items
    _log("requests 목록 파싱 실패 → Selenium 목록")
    return _fetch_list_via_selenium(board, cat, limit)


def _fetch_list_html(url: str) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
        ),
        "Referer": "https://www.hoseo.ac.kr/",
    }
    res = requests.get(url, headers=headers, timeout=20, verify=False)
    res.raise_for_status()
    res.encoding = res.apparent_encoding or "utf-8"
    return res.text or ""


def _parse_list_html(
    html: str,
    board: str,
    cat: str,
    limit: int,
) -> List[Dict[str, str]]:
    if not html:
        return []
    found: List[Dict[str, str]] = []
    seen: set[str] = set()
    for m in _VIEW_RE.finditer(html):
        nid = m.group(1)
        title = html_unescape(re.sub(r"\s+", " ", m.group(2)).strip())
        if not nid or not title or nid in seen:
            continue
        seen.add(nid)
        tail = html[m.end() : m.end() + 800]
        dm = _DATE_RE.search(tail)
        date_text = dm.group(1) if dm else ""
        found.append(
            {
                "id": nid,
                "title": title,
                "date": date_text,
                "schCategorycode": cat,
                "board_action": board,
                "url": _view_url(nid, board, cat),
            }
        )
        if len(found) >= max(limit * 3, 30):
            break
    found.sort(key=lambda x: x.get("date") or "", reverse=True)
    return found[:limit]


def _fetch_list_via_selenium(board: str, cat: str, limit: int) -> List[Dict[str, str]]:
    from selenium.webdriver.common.by import By
    from crawler.incremental_notice_update import _parse_list_row

    crawler = HoseoRealCrawler(headless=True)
    try:
        crawler.set_board(board_action=board, sch_categorycode=cat)
        crawler.driver.get(crawler.list_url_template.format(1))
        rows = crawler.driver.find_elements(By.CSS_SELECTOR, "table tbody tr")
        parsed: List[Dict[str, str]] = []
        for row in rows:
            item = _parse_list_row(row, board, cat)
            if not item:
                continue
            item["url"] = _view_url(item["id"], board, cat)
            parsed.append(item)
        parsed.sort(key=lambda x: x.get("date") or "", reverse=True)
        return parsed[:limit]
    finally:
        try:
            crawler.driver.quit()
        except Exception:
            pass


def _is_crawled(notice_id: str) -> bool:
    info = RAW_DIR / notice_id / "info.json"
    processed = PROCESSED_DIR / f"{notice_id}.json"
    return info.exists() or processed.exists()


def _crawl_if_needed(target: Dict[str, str]) -> None:
    nid = str(target.get("id") or "")
    if not nid or _is_crawled(nid):
        return
    _log(f"신규 → 상세 크롤: {nid} {target.get('title')}")
    crawler = HoseoRealCrawler(headless=True)
    try:
        ok = crawler.crawl_details(
            nid,
            target.get("title") or "",
            target.get("date") or "",
            sch_categorycode=target.get("schCategorycode"),
            board_action=target.get("board_action"),
        )
        _log(f"크롤 결과 {nid}: {ok}")
    finally:
        try:
            crawler.driver.quit()
        except Exception:
            pass


def _build_alert_item(target: Dict[str, str]) -> Dict[str, Any]:
    nid = str(target.get("id") or "")
    refined: Dict[str, Any] = {}
    raw_info: Dict[str, Any] = {}
    processed_path = PROCESSED_DIR / f"{nid}.json"
    raw_path = RAW_DIR / nid / "info.json"
    if processed_path.exists():
        try:
            refined = json.loads(processed_path.read_text(encoding="utf-8")) or {}
        except Exception:
            refined = {}
    if raw_path.exists():
        try:
            raw_info = json.loads(raw_path.read_text(encoding="utf-8")) or {}
        except Exception:
            raw_info = {}
    meta = refined.get("metadata") if isinstance(refined.get("metadata"), dict) else {}

    def _m(key: str) -> str:
        return str(meta.get(key) or refined.get(key) or "").strip()

    url = str(
        refined.get("url")
        or raw_info.get("url")
        or target.get("url")
        or _view_url(
            nid,
            target.get("board_action") or HoseoRealCrawler.DEFAULT_BOARD_ACTION,
            target.get("schCategorycode") or HoseoRealCrawler.DEFAULT_CATEGORY_CODE,
        )
    ).strip()
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    if not url.startswith("https://"):
        url = _view_url(
            nid,
            target.get("board_action") or HoseoRealCrawler.DEFAULT_BOARD_ACTION,
            target.get("schCategorycode") or HoseoRealCrawler.DEFAULT_CATEGORY_CODE,
        )

    return normalize_alert_item(
        {
            "notice_id": nid,
            "title": str(
                refined.get("title") or raw_info.get("title") or target.get("title") or ""
            ).strip(),
            "date": str(
                refined.get("date") or raw_info.get("date") or target.get("date") or ""
            ).strip(),
            "url": url,
            "category": _m("category"),
            "major_category": _m("major_category"),
            "target": _m("target"),
            "entity": _m("entity"),
        }
    )


def pick_demo_target(recent: List[Dict[str, str]]) -> Optional[Dict[str, str]]:
    """날짜 기준 가장 최근 공지 1건만 고른다."""
    if not recent:
        return None
    target = recent[0]
    _log(f"최신 공지 {target.get('id')} {target.get('date')} {target.get('title')}")
    return target


def post_spring_webhook(callback_url: str, item: Dict[str, Any]) -> Dict[str, Any]:
    api_key = os.getenv("NOTICE_EVENT_API_KEY", "hoseo-lens-secret-key")
    spring_item = to_spring_notice_item(item, fill_major=True)
    payload = {
        "source": "demo",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "count": 1,
        "items": [spring_item],
    }
    headers = {
        "X-API-Key": api_key,
        "Content-Type": "application/json",
    }
    if "ngrok" in (callback_url or "").lower():
        headers["ngrok-skip-browser-warning"] = "true"
    res = requests.post(callback_url, headers=headers, json=payload, timeout=30)
    body = res.text[:300]
    _log(
        f"webhook {res.status_code} category={spring_item.get('category')!r} "
        f"major={spring_item.get('major_category')!r} url={spring_item.get('url')} {body}"
    )
    return {"status_code": res.status_code, "body": body, "item": spring_item}


def run_demo_notice_event(callback_url: str) -> Dict[str, Any]:
    """백그라운드 작업. 목록 → (필요 시 크롤) → Spring 웹훅."""
    with _crawl_lock:
        recent = fetch_recent_board_notices()
        if not recent:
            raise RuntimeError("공지 목록을 가져오지 못했습니다.")
        target = pick_demo_target(recent)
        if not target:
            raise RuntimeError("보낼 공지가 없습니다.")
        crawled_before = _is_crawled(str(target["id"]))
        _crawl_if_needed(target)
        item = _build_alert_item(target)
        save_new_notice_alerts([item])
        result = post_spring_webhook(callback_url, item)
        result["crawled"] = not crawled_before
        result["notice_id"] = str(target["id"])
        return result


def validate_callback_url(url: str) -> str:
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("callback_url must be http(s)")
    return raw
