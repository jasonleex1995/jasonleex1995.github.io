#!/usr/bin/env python3
"""Site-wide integrity checker for jasonleex1995.github.io (stdlib only).

Usage:
    python3 scripts/check.py          # fast static checks
    python3 scripts/check.py --full   # also run projects/dot-qr/check.js via node
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import urllib.parse
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE_ORIGIN = 'https://jasonleex1995.github.io/'

VOID_TAGS = frozenset({
    'area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input',
    'link', 'meta', 'param', 'source', 'track', 'wbr',
})
DATE_YM_RE = re.compile(r'^\d{4}-(?:0[1-9]|1[0-2])$')
BOOK_DATE_RE = re.compile(r'\b(\d{4})\.(\d{2})\.(\d{2})\b')
REQUIRED_OG = ('og:type', 'og:site_name', 'og:title', 'og:description', 'og:image', 'og:url', 'twitter:card')


def image_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from WebP (VP8/VP8L/VP8X), PNG, or JPEG without third-party deps."""
    with path.open('rb') as f:
        head = f.read(32)
        if len(head) >= 24 and head[:8] == b'\x89PNG\r\n\x1a\n' and head[12:16] == b'IHDR':
            return struct.unpack('>II', head[16:24])
        if len(head) >= 16 and head[:4] == b'RIFF' and head[8:12] == b'WEBP':
            chunk = head[12:16]
            if chunk == b'VP8 ' and len(head) >= 30 and head[23:26] == b'\x9d\x01\x2a':
                w, h = struct.unpack('<HH', head[26:30])
                return (w & 0x3FFF, h & 0x3FFF)
            if chunk == b'VP8L' and len(head) >= 25 and head[20] == 0x2F:
                bits = struct.unpack('<I', head[21:25])[0]
                return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
            if chunk == b'VP8X' and len(head) >= 30:
                return (int.from_bytes(head[24:27], 'little') + 1,
                        int.from_bytes(head[27:30], 'little') + 1)
            raise ValueError(f'unsupported WebP chunk {chunk!r}')
        if len(head) >= 2 and head[:2] == b'\xff\xd8':
            f.seek(2)
            while True:
                b = f.read(1)
                if not b:
                    break
                if b != b'\xff':
                    continue
                while b == b'\xff':
                    b = f.read(1)
                    if not b:
                        break
                if not b:
                    break
                marker = b[0]
                if marker in (0xD8, 0xD9, 0xDA):
                    break
                if marker in (0x00, 0x01) or 0xD0 <= marker <= 0xD7:
                    continue
                seg = f.read(2)
                if len(seg) < 2:
                    break
                seg_len = struct.unpack('>H', seg)[0]
                if seg_len < 2:
                    break
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                              0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                    sof = f.read(5)
                    if len(sof) < 5:
                        break
                    h, w = struct.unpack('>HH', sof[1:5])
                    return (w, h)
                f.seek(seg_len - 2, os.SEEK_CUR)
    raise ValueError(f'unrecognized image format: {_rel(path)}')


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _is_external(url: str) -> bool:
    low = url.lower()
    return (
        not url
        or url.startswith('#')
        or url.startswith('//')
        or low.startswith(('http://', 'https://', 'mailto:', 'tel:', 'data:', 'javascript:'))
    )


def _exact_case_exists(path: Path) -> bool:
    """Verify exact filename casing on case-insensitive filesystems (e.g. macOS APFS)."""
    if not path.exists():
        return False
    try:
        rel_parts = path.resolve().relative_to(ROOT.resolve()).parts
    except ValueError:
        return False
    cur = ROOT.resolve()
    for part in rel_parts:
        try:
            entries = os.listdir(cur)
        except OSError:
            return False
        if part not in entries:
            return False
        cur = cur / part
    return True


def _resolve_local(base_dir: Path, raw_url: str, *, allow_dir: bool = True) -> Path | None:
    """Resolve a local href/src against base_dir (or ROOT if root-absolute).

    Returns the resolved existing file Path with exact casing, or None if missing or outside ROOT.
    """
    clean = urllib.parse.unquote(urllib.parse.urlsplit(raw_url).path)
    if clean.startswith('/'):
        target = ROOT / clean.lstrip('/') if clean != '/' else ROOT / 'index.html'
    else:
        target = base_dir / clean
    try:
        resolved = target.resolve()
        resolved.relative_to(ROOT.resolve())
    except ValueError:
        return None
    if resolved.is_file() and _exact_case_exists(target):
        return resolved
    if allow_dir and resolved.is_dir() and _exact_case_exists(target):
        idx = target / 'index.html'
        if idx.resolve().is_file() and _exact_case_exists(idx):
            return idx.resolve()
    return None


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.refs: list[tuple[str, str, str]] = []
        self.stylesheets: list[str] = []
        self.icons: list[str] = []
        self.meta: dict[str, str] = {}
        self.footer_links: list[tuple[str, str, str, str, str]] = []
        self._footer_depth = 0
        self._footer_a: dict | None = None

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        attr_map = {k.lower(): (v if v is not None else '') for k, v in attrs}
        classes = set(attr_map.get('class', '').split())

        for attr_name in ('href', 'src'):
            if attr_name in attr_map:
                self.refs.append((t, attr_name, attr_map[attr_name]))

        if t == 'link':
            rels = set(attr_map.get('rel', '').lower().split())
            href = attr_map.get('href', '')
            if 'stylesheet' in rels:
                self.stylesheets.append(href)
            if 'icon' in rels:
                self.icons.append(href)
        elif t == 'meta':
            key = (attr_map.get('property') or attr_map.get('name') or '').strip().lower()
            if key and 'content' in attr_map:
                self.meta[key] = attr_map['content'].strip()

        if self._footer_depth > 0:
            if t not in VOID_TAGS:
                self._footer_depth += 1
            if t == 'a':
                self._footer_a = {
                    'href': attr_map.get('href', ''),
                    'class': ' '.join(sorted(classes)),
                    'data-user': attr_map.get('data-user', ''),
                    'data-domain': attr_map.get('data-domain', ''),
                    'text': [],
                }
        elif 'footer-links' in classes and t not in VOID_TAGS:
            self._footer_depth = 1

    def handle_data(self, data):
        if self._footer_a is not None:
            self._footer_a['text'].append(data)

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in VOID_TAGS:
            return
        if self._footer_depth > 0:
            if t == 'a' and self._footer_a is not None:
                a = self._footer_a
                self.footer_links.append((
                    a['href'],
                    a['class'],
                    a['data-user'],
                    a['data-domain'],
                    ' '.join(''.join(a['text']).split()),
                ))
                self._footer_a = None
            self._footer_depth -= 1


class BooksParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.sections: list[dict] = []
        self._in_section = False
        self._in_h2 = False
        self._card_depth = 0
        self._card_meta_depth = 0
        self._card_title_depth = 0
        self._cur_card: dict | None = None

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        attr_map = {k.lower(): (v if v is not None else '') for k, v in attrs}
        classes = set(attr_map.get('class', '').split())

        if t == 'section':
            self._in_section = True
            self.sections.append({'heading': '', 'cards': []})
            return

        if not self._in_section:
            return

        if t == 'h2' and self._card_depth == 0:
            self._in_h2 = True

        if self._card_depth > 0:
            if t not in VOID_TAGS:
                self._card_depth += 1
            if self._card_meta_depth > 0:
                if t not in VOID_TAGS:
                    self._card_meta_depth += 1
            elif 'book-card-meta' in classes and t not in VOID_TAGS:
                self._card_meta_depth = 1
            if self._card_title_depth > 0:
                if t not in VOID_TAGS:
                    self._card_title_depth += 1
            elif 'book-card-title' in classes and t not in VOID_TAGS:
                self._card_title_depth = 1
        elif 'book-card' in classes and t not in VOID_TAGS:
            self._card_depth = 1
            self._cur_card = {'title': [], 'meta': [], 'all': []}

    def handle_data(self, data):
        if self._in_h2 and self.sections:
            self.sections[-1]['heading'] += data
        if self._cur_card is not None:
            self._cur_card['all'].append(data)
            if self._card_meta_depth > 0:
                self._cur_card['meta'].append(data)
            if self._card_title_depth > 0:
                self._cur_card['title'].append(data)

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in VOID_TAGS:
            return
        if t == 'h2':
            self._in_h2 = False
        if self._card_depth > 0:
            if self._card_meta_depth > 0:
                self._card_meta_depth -= 1
            if self._card_title_depth > 0:
                self._card_title_depth -= 1
            self._card_depth -= 1
            if self._card_depth == 0 and self._cur_card is not None:
                self.sections[-1]['cards'].append({
                    'title': ' '.join(''.join(self._cur_card['title']).split()),
                    'meta': ' '.join(''.join(self._cur_card['meta']).split()),
                    'all': ' '.join(''.join(self._cur_card['all']).split()),
                })
                self._cur_card = None
        elif t == 'section':
            self._in_section = False


def check_nojekyll() -> tuple[str, list[str], str]:
    p = ROOT / '.nojekyll'
    if p.is_file():
        return ('.nojekyll', [], 'present at repo root')
    return ('.nojekyll', ['.nojekyll is missing at repo root'], '')


def check_gallery_json() -> tuple[str, list[str], str]:
    name = 'data/gallery.json'
    path = ROOT / 'data' / 'gallery.json'
    errors: list[str] = []
    if not path.is_file():
        return (name, ['data/gallery.json does not exist'], '')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        return (name, [f'invalid JSON: {exc}'], '')

    items = data.get('items') if isinstance(data, dict) else None
    if not isinstance(items, list):
        return (name, ['top-level "items" must be a JSON array'], '')

    dirs = {'photo': ROOT / 'assets' / 'photos', 'drawing': ROOT / 'assets' / 'drawings'}
    thumbs_dir = ROOT / 'assets' / 'photos' / 'thumbs'

    for i, item in enumerate(items):
        label = f'items[{i}]'
        if not isinstance(item, dict):
            errors.append(f'{label}: entry must be an object')
            continue
        itype = item.get('type')
        fname = item.get('file')
        date = item.get('date')

        if itype not in dirs:
            errors.append(f'{label}: invalid type {itype!r}')
            continue
        if not isinstance(fname, str) or not fname.strip():
            errors.append(f'{label}: missing/empty "file"')
            continue

        label = f'items[{i}] ({itype}/{fname})'
        if not isinstance(date, str) or not DATE_YM_RE.fullmatch(date):
            errors.append(f'{label}: date {date!r} does not match YYYY-MM')

        img_path = dirs[itype] / fname
        if not (img_path.is_file() and _exact_case_exists(img_path)):
            errors.append(f'{label}: missing file (or case mismatch) {_rel(img_path)}')
            continue

        if itype == 'photo':
            thumb_path = thumbs_dir / fname
            if not (thumb_path.is_file() and _exact_case_exists(thumb_path)):
                errors.append(f'{label}: missing thumbnail (or case mismatch) {_rel(thumb_path)}')

        has_w, has_h = 'w' in item, 'h' in item
        if has_w != has_h:
            errors.append(f'{label}: must specify both "w" and "h" together')
        elif has_w and has_h:
            w, h = item['w'], item['h']
            if (isinstance(w, bool) or not isinstance(w, int) or w <= 0
                    or isinstance(h, bool) or not isinstance(h, int) or h <= 0):
                errors.append(f'{label}: w/h must be positive integers, got ({w!r}, {h!r})')
            else:
                try:
                    actual_w, actual_h = image_dimensions(img_path)
                    if (w, h) != (actual_w, actual_h):
                        errors.append(
                            f'{label}: w/h ({w}x{h}) does not match actual {_rel(img_path)} '
                            f'({actual_w}x{actual_h})'
                        )
                except ValueError as exc:
                    errors.append(f'{label}: failed to read dimensions: {exc}')

    return (name, errors, f'{len(items)} items checked')


def check_no_raw_pngs() -> tuple[str, list[str], str]:
    name = 'no raw PNGs'
    errors: list[str] = []
    # Photos must never keep raw PNGs in the repo (assets/photos/README.md).
    photos_dir = ROOT / 'assets' / 'photos'
    if not photos_dir.is_dir():
        errors.append('missing directory assets/photos')
    else:
        for p in sorted(photos_dir.rglob('*')):
            if p.is_file() and p.suffix.lower() == '.png':
                errors.append(f'raw photo PNG should not be committed: {_rel(p)}')

    # Drawings allow PNG when intentionally registered in data/gallery.json
    # (assets/drawings/README.md), so only flag unregistered stray PNGs.
    drawings_dir = ROOT / 'assets' / 'drawings'
    registered_drawings: set[str] = set()
    gallery_path = ROOT / 'data' / 'gallery.json'
    if gallery_path.is_file():
        try:
            gdata = json.loads(gallery_path.read_text(encoding='utf-8'))
            for it in gdata.get('items', []):
                if isinstance(it, dict) and it.get('type') == 'drawing' and isinstance(it.get('file'), str):
                    registered_drawings.add(it['file'])
        except json.JSONDecodeError:
            pass
    if not drawings_dir.is_dir():
        errors.append('missing directory assets/drawings')
    else:
        for p in sorted(drawings_dir.rglob('*')):
            if p.is_file() and p.suffix.lower() == '.png':
                rel_in_drawings = str(p.relative_to(drawings_dir)).replace(os.sep, '/')
                if rel_in_drawings not in registered_drawings:
                    errors.append(f'stray unregistered drawing PNG: {_rel(p)}')
    return (name, errors, 'assets/photos and assets/drawings clean')


def check_projects_json() -> tuple[str, list[str], str]:
    name = 'data/projects.json'
    path = ROOT / 'data' / 'projects.json'
    errors: list[str] = []
    if not path.is_file():
        return (name, ['data/projects.json does not exist'], '')
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        return (name, [f'invalid JSON: {exc}'], '')

    projects = data.get('projects') if isinstance(data, dict) else None
    if not isinstance(projects, list):
        return (name, ['top-level "projects" must be a JSON array'], '')

    for i, proj in enumerate(projects):
        if not isinstance(proj, dict):
            errors.append(f'projects[{i}]: entry must be an object')
            continue
        title = proj.get('title', f'projects[{i}]')
        url = proj.get('url', '')
        if not isinstance(url, str) or not url.strip():
            errors.append(f'{title}: missing "url"')
        elif not _is_external(url):
            if _resolve_local(ROOT, url) is None:
                errors.append(f'{title}: url {url!r} does not resolve to an existing file or index.html')

        preview = proj.get('preview')
        if preview is not None:
            if not isinstance(preview, dict):
                errors.append(f'{title}: "preview" must be an object')
            else:
                for key in ('video', 'image'):
                    val = preview.get(key)
                    if val:
                        if not isinstance(val, str):
                            errors.append(f'{title}: preview.{key} must be a string')
                        elif not _is_external(val) and _resolve_local(ROOT, val) is None:
                            errors.append(f'{title}: preview.{key} {val!r} does not exist')

    return (name, errors, f'{len(projects)} projects checked')


def check_books_html() -> tuple[str, list[str], str]:
    name = 'books.html'
    path = ROOT / 'books.html'
    errors: list[str] = []
    if not path.is_file():
        return (name, ['books.html does not exist'], '')

    parser = BooksParser()
    parser.feed(path.read_text(encoding='utf-8'))

    if not parser.sections:
        return (name, ['no <section> elements found in books.html'], '')

    total_books = 0
    for idx, sec in enumerate(parser.sections):
        heading = sec['heading'].strip() or f'section #{idx + 1}'
        cards = sec['cards']
        if not cards:
            errors.append(f'section "{heading}": contains no .book-card items')
            continue
        prev_date: datetime.date | None = None
        prev_title = ''
        for card in cards:
            total_books += 1
            title = card['title'] or '(untitled)'
            source_text = card['meta'] or card['all']
            m = BOOK_DATE_RE.search(source_text)
            if not m:
                errors.append(f'section "{heading}", "{title}": missing YYYY.MM.DD date')
                continue
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                cur_date = datetime.date(y, mo, d)
            except ValueError:
                errors.append(f'section "{heading}", "{title}": invalid date {m.group(0)}')
                continue
            if prev_date is not None and cur_date > prev_date:
                errors.append(
                    f'section "{heading}": dates not descending — '
                    f'"{prev_title}" ({prev_date:%Y.%m.%d}) before "{title}" ({cur_date:%Y.%m.%d})'
                )
            prev_date = cur_date
            prev_title = title

    if total_books == 0:
        errors.append('no .book-card elements found in books.html')

    return (name, errors, f'{len(parser.sections)} sections, {total_books} books')


def _live_pages() -> list[Path]:
    pages = [
        ROOT / 'index.html',
        ROOT / 'resume.html',
        ROOT / 'projects.html',
        ROOT / 'books.html',
        ROOT / 'gallery.html',
        ROOT / '404.html',
    ]
    projects_dir = ROOT / 'projects'
    if projects_dir.is_dir():
        for p in sorted(projects_dir.glob('*/index.html')):
            if p.parent.name != '_template':
                pages.append(p)
    return pages


def check_html_pages() -> tuple[str, list[str], str]:
    name = 'HTML pages'
    errors: list[str] = []
    pages = _live_pages()
    baseline_footer: tuple[str, list] | None = None

    for page in pages:
        rel = _rel(page)
        if not page.is_file():
            errors.append(f'{rel}: file missing')
            continue

        parser = PageParser()
        parser.feed(page.read_text(encoding='utf-8'))

        # 1. Footer consistency
        if not parser.footer_links:
            errors.append(f'{rel}: missing .footer-links')
        elif baseline_footer is None:
            baseline_footer = (rel, parser.footer_links)
        elif parser.footer_links != baseline_footer[1]:
            errors.append(
                f'{rel}: .footer-links {parser.footer_links} != '
                f'{baseline_footer[0]} {baseline_footer[1]}'
            )

        # 2. Local href/src resolution
        for tag, attr, val in parser.refs:
            v = val.strip()
            if _is_external(v):
                continue
            if _resolve_local(page.parent, v) is None:
                errors.append(f'{rel}: broken local {attr}="{val}" on <{tag}>')

        # 3. Project pages stylesheet path
        is_project_page = (
            page.parent.parent == ROOT / 'projects' and page.name == 'index.html'
        )
        if is_project_page:
            if '../../styles.css' not in parser.stylesheets:
                errors.append(
                    f'{rel}: project page must load relative "../../styles.css" '
                    f'(found {parser.stylesheets})'
                )
            if '/styles.css' in parser.stylesheets:
                errors.append(f'{rel}: project page must not use root-absolute "/styles.css"')

        # 4. 404.html root-absolute assets and links
        if page == ROOT / '404.html':
            if '/styles.css' not in parser.stylesheets:
                errors.append(f'{rel}: must use root-absolute "/styles.css" (found {parser.stylesheets})')
            if '/assets/favicon.ico' not in parser.icons:
                errors.append(f'{rel}: must use root-absolute "/assets/favicon.ico" (found {parser.icons})')
            for tag, attr, val in parser.refs:
                v = val.strip()
                if not _is_external(v) and not v.startswith('/'):
                    errors.append(f'{rel}: local {attr}="{val}" on <{tag}> must be root-absolute (starts with "/")')
        else:
            # 5. Required OG / Twitter Card meta tags on live content pages
            missing_meta = [k for k in REQUIRED_OG if not parser.meta.get(k)]
            if missing_meta:
                errors.append(f'{rel}: missing meta tag(s): {", ".join(missing_meta)}')
            og_image = parser.meta.get('og:image', '')
            if og_image:
                if not og_image.startswith(('https://', 'http://')):
                    errors.append(f'{rel}: og:image {og_image!r} must be an absolute URL')
                elif og_image.startswith(SITE_ORIGIN):
                    img_rel = og_image[len(SITE_ORIGIN):]
                    if _resolve_local(ROOT, img_rel, allow_dir=False) is None:
                        errors.append(f'{rel}: og:image {og_image!r} does not resolve to an existing file')

    return (name, errors, f'{len(pages)} live pages checked')


def check_dot_qr_js() -> tuple[str, list[str], str]:
    name = 'projects/dot-qr/check.js'
    script = ROOT / 'projects' / 'dot-qr' / 'check.js'
    if not script.is_file():
        return (name, ['projects/dot-qr/check.js does not exist'], '')
    node = shutil.which('node')
    if not node:
        for candidate in ('/opt/homebrew/bin/node', '/usr/local/bin/node'):
            if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
                node = candidate
                break
    if not node:
        return (name, ['node binary not found in PATH or /opt/homebrew/bin/node'], '')
    proc = subprocess.run(
        [node, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        out = (proc.stderr or proc.stdout or '').strip().splitlines()
        summary = out[-1] if out else f'exited with code {proc.returncode}'
        return (name, [f'check.js failed ({proc.returncode}): {summary}'], '')
    last_line = next((ln.strip() for ln in reversed(proc.stdout.splitlines()) if ln.strip()), 'ok')
    return (name, [], last_line)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description='Site-wide integrity checker.')
    ap.add_argument(
        '--full',
        action='store_true',
        help='Also run projects/dot-qr/check.js via node.',
    )
    args = ap.parse_args(argv)

    checks = [
        check_nojekyll,
        check_gallery_json,
        check_no_raw_pngs,
        check_projects_json,
        check_books_html,
        check_html_pages,
    ]
    if args.full:
        checks.append(check_dot_qr_js)

    passed = 0
    failed = 0
    for fn in checks:
        cat, errs, detail = fn()
        if errs:
            failed += 1
            print(f'[FAIL] {cat} ({len(errs)} issue{"s" if len(errs) != 1 else ""})')
            for e in errs:
                print(f'  - {e}')
        else:
            passed += 1
            print(f'[PASS] {cat} — {detail}')

    print(f'\nTotal: {passed} passed, {failed} failed')
    return 0 if failed == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
