"""Deterministic item facts used by HOW v2 (bt4rec.behavior.how_v2).

describe_item(info, video_games)  CDs / Video_Games / generic: franchise (series), creator (brand / artist),
                                  platform, item type, digital vs physical, genre / sub-genre, from title,
                                  description and categories (store categories are filtered out).
describe_book(info, tags)         Books, title only (the information the baselines get): series and format
                                  from the title; genre / subgenre / topic / audience only when an optional
                                  title-tag file is given (data/<dataset>/item_tags.json). Author is off.

The keys are short codes: fr = series/franchise, cr = creator, pf = platform, ty = item type,
dg = digital/physical, gr / gn = genre, sg = sub-genre / style, tp = topics, au = audience, fm = format.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PLATFORMS = (  # first match wins: specific before generic
    ('PlayStation 5', r'playstation 5|\bps5\b'), ('PlayStation 4', r'playstation 4|\bps4\b'),
    ('PlayStation 3', r'playstation 3|\bps3\b'), ('PlayStation 2', r'playstation 2|\bps2\b'),
    ('PS Vita', r'\bvita\b'), ('PSP', r'\bpsp\b'),
    ('PlayStation', r'\bpsone\b|\bps1\b|playstation(?! [2-5]| vita| portable)'),
    ('Xbox One', r'xbox one'), ('Xbox 360', r'xbox 360|\b360\b'), ('Xbox', r'\bxbox\b'),
    ('Nintendo Switch', r'nintendo switch|\bswitch\b'), ('Wii U', r'wii u\b'), ('Wii', r'\bwii\b'),
    ('Nintendo 3DS', r'\b3ds\b'), ('Nintendo DS', r'nintendo ds|\bdsi\b|\bnds\b|\bds\b'),
    ('GameCube', r'gamecube'), ('Nintendo 64', r'nintendo 64|\bn64\b'), ('SNES', r'\bsnes\b|super nintendo'),
    ('NES', r'\bnes\b'), ('Game Boy Advance', r'game ?boy advance|\bgba\b'), ('Game Boy', r'game ?boy'),
    ('Sega Genesis', r'sega genesis|\bgenesis\b|mega drive'), ('Sega Saturn', r'sega saturn'),
    ('Dreamcast', r'dreamcast'), ('Atari', r'\batari\b'), ('Neo Geo', r'neo ?geo'),
    ('PC', r'\bpc\b|windows|\bmac\b|steam|online game code|\bdownload\b'),
)
GENRES = (('RPG', r'\brpg\b|role[- ]playing'), ('shooter', r'shooter|\bfps\b|first[- ]person'),
          ('racing', r'racing|\brace\b|kart\b'),
          ('sports', r'\bnba\b|\bnfl\b|\bnhl\b|\bmlb\b|fifa|madden|soccer|football|basketball|baseball|hockey|'
                     r'golf|tennis|skate'),
          ('fighting', r'fighting game|street fighter|tekken|mortal kombat|smash bros'),
          ('strategy', r'strategy|tower defense|\brts\b|tactic'), ('puzzle', r'puzzle|hidden object|match[- ]3|mahjong'),
          ('simulation', r'simulat|tycoon|farm'), ('platformer', r'platformer|side[- ]scroll'),
          ('horror', r'horror|survival|zombie'), ('action-adventure', r'adventure|action'))
TYPES = (('in-game currency / DLC', r'cash card|points card|\bpoints\b|currency|gift card|\bdlc\b|season pass|'
                                    r'expansion|add-on'),
         ('skin / case', r'\bskin|decal|sticker|\bcase\b|shell|cover|protector|sleeve|\bbag\b'),
         ('controller / input device', r'controller|gamepad|joystick|\bwheel\b|remote|\bmouse\b|keyboard|headset|'
                                       r'headphone|\bpad\b|nunchuk|thumb grip|\bgrip'),
         ('charger / cable', r'charg|battery|adapter|cable|\bdock\b|power supply'),
         ('console', r'\bconsole\b|system bundle'))
DIGITAL = re.compile(r'\[download\]|online game code|digital code|\bdlc\b|download')
NOISE_CATS = ("today's deals", 'autorip', 'vinyl store', 'cd rarities', 'imports', 'rhino records',
              'universal music group', 'cds $', 'cds under', 'general')


def _flat(x: Any) -> List[str]:
    out: List[str] = []
    for v in x if isinstance(x, list) else [x]:
        out += _flat(v) if isinstance(v, list) else ([str(v)] if v is not None else [])
    return out


def _first(table: Sequence[Tuple[str, str]], text: str) -> Optional[str]:
    return next((name for name, pat in table if re.search(pat, text)), None)


_ROMAN = {'ii', 'iii', 'iv', 'v', 'vi', 'vii', 'viii', 'ix', 'x', 'xi', 'xii'}


def franchise_key(title: str) -> Optional[str]:
    """Up to 2 leading words, stopping before a sequel number ("Halo 4" -> "halo",
    "NBA 2K16" -> "nba", "Assassin's Creed IV" -> "assassins creed")."""
    t = re.sub(r'[\(\[].*?[\)\]]', ' ', title.lower())
    t = re.split(r' - |:', t)[0]
    toks = [w for w in re.sub(r'[^a-z0-9 ]', '', t.replace("'", '')).split() if w]
    while toks and toks[0] in ('the', 'a', 'an'):
        toks = toks[1:]
    out = []
    for i, w in enumerate(toks[:2]):
        if i and (any(ch.isdigit() for ch in w) or w in _ROMAN):
            break
        out.append(w)
    return ' '.join(out) if out else None


def _artist(title: str, descs: Iterable[str]) -> Optional[str]:
    t = title.lower().strip()
    for d in descs:
        d = d.strip()
        if not d or len(d) > 150:
            continue
        if ' ~ ' in d:
            return d.split(' ~ ')[0].strip() or None
        dl = d.lower()
        if t and dl.startswith(t + ' by '):
            return d[len(t) + 4:].strip(' .') or None
        if t and ' - ' in d and t in dl:
            head = d.split(' - ')[0].strip()
            if head and head.lower() != t:
                return head
    return None


def describe_item(info: Dict[str, Any], video_games: bool) -> Dict[str, Optional[str]]:
    title = str(info.get('title') or info.get('name') or '').replace('&amp;', '&')
    tl = title.lower()
    cats = [c.replace('&amp;', '&') for c in _flat(info.get('category') or info.get('categories')
                                                     or info.get('main_cat') or []) if c and c.lower() != 'nan']
    descs = _flat(info.get('description') or [])
    out: Dict[str, Optional[str]] = {'title': title, 'fr': franchise_key(title) if title else None}
    creator = str(info.get('brand') or info.get('artist') or info.get('author') or '').strip() or _artist(title, descs)
    out['cr'] = creator if creator and creator.lower() not in ('unknown', 'various artists', 'various', 'n/a') else None
    if video_games:
        head = ' '.join(descs)[:400].lower()
        out['pf'] = _first(PLATFORMS, tl) or _first(PLATFORMS, head)
        out['ty'] = _first(TYPES, tl) or 'game'
        out['dg'] = 'digital' if DIGITAL.search(tl) else 'physical'
        out['gr'] = _first(GENRES, tl + ' ' + head)
        out['gn'] = out['sg'] = None
    else:
        real = [c for c in cats[1:] if not any(n in c.lower() for n in NOISE_CATS)]
        out['gn'] = real[0] if real else None
        out['sg'] = real[-1] if len(real) > 1 else None
        out['pf'] = out['ty'] = out['dg'] = out['gr'] = None
    return out


# ---- Books: only the TITLE (the same information the baselines get; no description, no extra metadata).
# Code reads the series from the title ("(Nancy Drew, Book 12)", "(Dune #1)") and the format from title words;
# genre / subgenre / topics / audience come only from an optional title-tag file, data/Books/item_tags.json
# ({item_id: {"genre": ..., "subgenre": ..., "topics": [...], "audience": ..., "series": ...}}).
BOOK_SERIES = [re.compile(p, re.I) for p in (
    r'\(([^()]{2,60}?)[,:;]?\s*(?:book|bk\.?|vol\.?|volume|no\.?|part)\s*#?\s*\d+\)',
    r'\(([^()]{2,60}?)\s*#\s*\d+\)',
    r'\(([^()]{2,60}?)\s+series\)',
)]
BOOK_FORMATS = (('audiobook', r'audio ?cd|audiobook|audible|mp3 cd|cassette|unabridged|abridged'),
                ('ebook', r'kindle|ebook|e-book'), ('box set', r'box(ed)? set|boxset'),
                ('board book', r'board book'), ('graphic novel', r'graphic novel|manga|comic'),
                ('large print', r'large print'), ('study guide', r'study guide|sparknotes|cliffsnotes|workbook'))
BOOK_GENRES = ('literature & fiction', 'mystery & thriller', 'romance', 'science fiction & fantasy', "children's",
               'teen & young adult', 'biography & memoir', 'history', 'religion & spirituality', 'self-help',
               'business & money', 'cookbooks & food', 'health & fitness', 'politics & social sciences',
               'science & math', 'arts & photography', 'humor', 'comics & graphic novels', 'poetry & drama',
               'travel', 'parenting & relationships', 'crafts & hobbies', 'education & reference',
               'computers & technology', 'sports & outdoors')
BOOK_SUBGENRES = (
    'literary fiction', 'historical fiction', 'contemporary fiction', "women's fiction", 'classics', 'short stories',
    'cozy mystery', 'detective & police procedural', 'psychological thriller', 'legal thriller', 'crime thriller',
    'espionage & political thriller', 'suspense', 'contemporary romance', 'historical romance', 'paranormal romance',
    'romantic suspense', 'erotic romance', 'christian fiction', 'western', 'epic fantasy', 'urban fantasy',
    'science fiction', 'dystopian & post-apocalyptic', 'space opera', 'horror', 'paranormal & supernatural',
    'picture book', 'early reader', 'middle grade fiction', "children's nonfiction", 'young adult fiction',
    'young adult fantasy & sci-fi', 'biography', 'memoir', 'us politics', 'world politics & current affairs',
    'military history', 'us history', 'world history', 'ancient & medieval history', 'true crime', 'christianity',
    'spirituality & new age', 'other religions', 'self-help', 'psychology', 'relationships & parenting',
    'business & management', 'personal finance', 'cooking', 'diet & nutrition', 'health & fitness', 'medicine',
    'science', 'nature & animals', 'travel', 'art & photography', 'music & film', 'sports', 'crafts & hobbies',
    'home & garden', 'humor', 'poetry', 'drama & plays', 'graphic novels & comics', 'manga', 'education & study',
    'reference & language', 'computers & technology', 'philosophy', 'social science', 'law', 'puzzles & games')
# subgenres/genres that only fit one side of the fiction flag; a tag on the wrong side is dropped
BOOK_FICTION_SG = set(BOOK_SUBGENRES[:BOOK_SUBGENRES.index('young adult fantasy & sci-fi') + 1]) - {"children's nonfiction"}
BOOK_NONFICTION_SG = set(BOOK_SUBGENRES) - BOOK_FICTION_SG - {
    'humor', 'poetry', 'drama & plays', 'graphic novels & comics', 'manga', 'puzzles & games'}
BOOK_FICTION_GN = {'literature & fiction', 'mystery & thriller', 'romance', 'science fiction & fantasy'}
BOOK_NONFICTION_GN = set(BOOK_GENRES) - BOOK_FICTION_GN - {
    "children's", 'teen & young adult', 'humor', 'comics & graphic novels', 'poetry & drama'}
def book_side(tags: Dict[str, Any]) -> str:
    """fiction / nonfiction: the subgenre decides when it is one-sided, else the flag ('' if unknown)."""
    sg = str(tags.get('subgenre') or '').strip().lower()
    fic = str(tags.get('fiction') or '').strip().lower()
    if fic == 'nonfiction' and sg in BOOK_FICTION_SG:
        return 'nonfiction'
    if sg in BOOK_NONFICTION_SG:
        return 'nonfiction'
    if sg in BOOK_FICTION_SG:
        return 'fiction'
    return fic if fic in ('fiction', 'nonfiction') else ''


BOOK_AUDIENCES = ('children', 'young adult')  # 'adult' is the default and links nothing
# broad words that would link unrelated books; topics also drop when they are too common (how_v2.configure)
BOOK_TOPIC_STOP = {
    'love', 'life', 'history', 'family', 'humor', 'humour', 'mystery', 'romance', 'novel', 'story', 'stories',
    'fiction', 'nonfiction', 'friendship', 'relationships', 'adventure', 'death', 'crime', 'war', 'religion', 'faith',
    'god', 'christianity', 'spirituality', 'self help', 'self improvement', 'personal growth', 'identity', 'morality',
    'women', 'men', 'children', 'kids', 'school', 'growing up', 'coming of age', 'drama', 'suspense', 'thriller',
    'fantasy', 'magic', 'science', 'politics', 'society', 'culture', 'america', 'united states', 'usa', 'world',
    'nature', 'animals', 'travel', 'journey', 'home', 'secrets', 'mystery solving', 'detective', 'murder',
    'investigation', 'marriage', 'loss', 'grief', 'hope', 'courage', 'survival', 'power', 'truth', 'memoir',
    'biography', 'education', 'learning', 'health', 'food', 'cooking', 'business', 'money', 'success', 'leadership',
    'music', 'art', 'sports', 'poetry', 'humanity', 'emotions', 'sex', 'erotica', 'passion', 'desire'}
BOOK_TOPIC_MAX_SHARE = .01  # topics on more than 1% of the profiled items are dropped as too common
# Author tags failed the series check (books of one regex series rarely got one consistent author, and popular
# names were reused for unrelated books -> false "same author" links), so they are OFF by default.
BOOK_USE_AUTHOR = False
# v4 tags carry author_confidence: with BOOK_USE_AUTHOR on, only 'high' authors are used
BOOK_AUTHOR_NEEDS_HIGH = True
# not a series: publisher / edition lines, or a genre / audience word
BOOK_SERIES_STOP = re.compile(r'large print|\bpress\b|edition|classics|library|publishing|thorndike|'
                              r'paperback|hardcover|unabridged|audio|\bbooks?\b$', re.I)


def _norm_name(x: Any) -> Optional[str]:
    v = re.sub(r'[^0-9a-z]+', ' ', str(x or '').lower()).strip()
    v = re.sub(r'^the ', '', v)
    return v if v and v not in ('unknown', 'none', 'n a', 'various', 'various authors', 'anonymous') else None


def _series_ok(v: Optional[str]) -> Optional[str]:
    if not v or BOOK_SERIES_STOP.search(v) or v in {g.replace('&', ' ').replace("'", ' ') for g in BOOK_GENRES} \
            or v.replace(' s', 's') in ('childrens', 'young adult', 'children', 'fiction', 'nonfiction'):
        return None
    return v


def book_series(title: str) -> Optional[str]:
    for p in BOOK_SERIES:
        m = p.search(title or '')
        if m:
            return _series_ok(_norm_name(m.group(1)))
    return None


def describe_book(info: Dict[str, Any], tags: Optional[Dict[str, Any]] = None) -> Dict[str, Optional[str]]:
    """Title-only description of a book (+ cached Gemma tags of the same title)."""
    title = str(info.get('title') or info.get('name') or '').replace('&amp;', '&')
    tags = tags or {}
    tl = title.lower()
    genre = str(tags.get('genre') or '').strip().lower()
    sub = str(tags.get('subgenre') or '').strip().lower()
    tops = tags.get('topics') or []
    tops = [tops] if isinstance(tops, str) else tops
    common = tags.get('_common_topics') or ()
    tops = sorted({t for t in (_norm_name(x) for x in tops[:3]) if t and len(t) > 2 and t not in BOOK_GENRES
                   and t not in BOOK_SUBGENRES and t not in BOOK_TOPIC_STOP and t not in common})
    aud = str(tags.get('audience') or '').strip().lower()
    fic = str(tags.get('fiction') or '').strip().lower()
    # the flag leans to 'fiction' (memoirs / politics books get 'fiction'), so only a 'nonfiction' flag
    # overrides a fiction-only subgenre / genre; a 'fiction' flag never removes a nonfiction subgenre
    if fic == 'nonfiction':
        sub = '' if sub in BOOK_FICTION_SG else sub
        genre = '' if genre in BOOK_FICTION_GN else genre
    out: Dict[str, Optional[str]] = dict.fromkeys(('pf', 'ty', 'dg', 'gr'))
    series = _series_ok(_norm_name(tags.get('series')))
    main = _norm_name(re.split(r'[:(\[]| - ', title)[0])
    if series and main and (series == main or main.startswith(series) and len(series) >= .6 * len(main)):
        series = None  # the tag repeated the title (e.g. "Living History" -> series "Living History")
    out.update(title=title, fr=book_series(title) or series,
               cr=_norm_name(tags.get('author')) if BOOK_USE_AUTHOR and (
                   not BOOK_AUTHOR_NEEDS_HIGH or str(tags.get('author_confidence', 'high')).lower() == 'high') else None,
               gn=genre if genre in BOOK_GENRES else None, au=aud if aud in BOOK_AUDIENCES else None,
               sg=sub if sub in BOOK_SUBGENRES else None, tp='|'.join(tops) or None,
               fm=next((f for f, p in BOOK_FORMATS if re.search(p, tl)), None))
    return out
