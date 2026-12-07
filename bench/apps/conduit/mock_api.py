"""In-memory RealWorld ("Conduit") API, enough for the Vue 3 front end in site/.

`ConduitApi.handle(method, path, query, body, headers)` returns (status, json-able). Each
benchmark run creates a fresh instance, so state never leaks between runs. Authentication is a
token "<username>" (the front end sends `Authorization: Token <token>`); this is a test double,
not a secure server.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

IMAGE = ("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='32' height='32'%3E"
         "%3Crect width='32' height='32' fill='%235cb85c'/%3E%3C/svg%3E")
EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)

SEED_USERS = {
    "alice": {"email": "alice@example.com", "password": "password123", "bio": "Writes about testing."},
    "bob": {"email": "bob@example.com", "password": "password123", "bio": "Reads about databases."},
}
SEED_ARTICLES = [
    ("alice", "Testing web apps with agents", "Why UI agents need written test flows", "Flows beat exploration.",
     ["testing", "agents"]),
    ("alice", "Flaky tests and how to fix them", "A short field guide", "Wait for state, not for time.",
     ["testing"]),
    ("bob", "Indexes for beginners", "What a B-tree buys you", "Read the query plan first.", ["databases"]),
    ("bob", "Pagination without surprises", "Offsets, cursors and ties", "Always sort by a unique key.",
     ["databases", "api"]),
    ("alice", "Designing small APIs", "Fewer endpoints, clearer errors", "Return the whole resource.", ["api"]),
    ("bob", "Writing release notes", "Tell users what changed", "Lead with the user-visible change.", ["writing"]),
]


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


class ConduitApi:
    def __init__(self) -> None:
        self.users: dict[str, dict] = {}
        self.articles: list[dict] = []
        self.comments: dict[str, list[dict]] = {}
        self.follows: set[tuple[str, str]] = set()  # (follower, followed)
        self.favorites: set[tuple[str, str]] = set()  # (user, slug)
        self._tick = 0
        self._comment_id = 0
        for name, data in SEED_USERS.items():
            self.users[name] = {"username": name, **data, "image": IMAGE}
        for author, title, description, body, tags in SEED_ARTICLES:
            self._add_article(author, title, description, body, tags)

    # --- helpers -----------------------------------------------------------
    def _now(self) -> str:
        self._tick += 1
        return (EPOCH + timedelta(minutes=self._tick)).strftime("%Y-%m-%dT%H:%M:%S.000Z")

    def _add_article(self, author: str, title: str, description: str, body: str, tags: list[str]) -> dict:
        stamp = self._now()
        article = {"slug": slugify(title), "title": title, "description": description, "body": body,
                   "tagList": list(tags), "createdAt": stamp, "updatedAt": stamp, "author": author}
        self.articles.append(article)
        self.comments[article["slug"]] = []
        return article

    def _user_json(self, user: dict) -> dict:
        return {"email": user["email"], "token": user["username"], "username": user["username"],
                "bio": user["bio"], "image": user["image"]}

    def _profile(self, username: str, viewer: str | None) -> dict:
        user = self.users[username]
        return {"username": username, "bio": user["bio"], "image": user["image"],
                "following": (viewer, username) in self.follows}

    def _article_json(self, article: dict, viewer: str | None) -> dict:
        slug = article["slug"]
        favorites = sum(1 for _, s in self.favorites if s == slug)
        out = {k: v for k, v in article.items() if k != "author"}
        out.update(favorited=(viewer, slug) in self.favorites, favoritesCount=favorites,
                   author=self._profile(article["author"], viewer))
        return out

    def _viewer(self, headers: dict) -> str | None:
        auth = headers.get("Authorization", "")
        token = auth.removeprefix("Token ").strip()
        return token if token in self.users else None

    def _find(self, slug: str) -> dict | None:
        return next((a for a in self.articles if a["slug"] == slug), None)

    # --- routing -----------------------------------------------------------
    def handle(self, method: str, path: str, query: dict[str, str], body: dict | None,
               headers: dict) -> tuple[int, dict]:
        viewer = self._viewer(headers)
        body = body or {}
        route = path.removeprefix("/api").rstrip("/")
        for verb, pattern, handler in self._routes():
            match = re.fullmatch(pattern, route)
            if verb == method and match:
                return handler(viewer, query, body, *match.groups())
        return 404, {"errors": {"route": [f"{method} {path} not found"]}}

    def _routes(self):
        return [
            ("POST", r"/users/login", self.login),
            ("POST", r"/users", self.register),
            ("GET", r"/user", self.current_user),
            ("PUT", r"/user", self.update_user),
            ("GET", r"/profiles/([^/]+)", self.profile),
            ("POST", r"/profiles/([^/]+)/follow", self.follow),
            ("DELETE", r"/profiles/([^/]+)/follow", self.unfollow),
            ("GET", r"/tags", self.tags),
            ("GET", r"/articles/feed", self.feed),
            ("GET", r"/articles", self.list_articles),
            ("POST", r"/articles", self.create_article),
            ("GET", r"/articles/([^/]+)", self.get_article),
            ("PUT", r"/articles/([^/]+)", self.update_article),
            ("DELETE", r"/articles/([^/]+)", self.delete_article),
            ("POST", r"/articles/([^/]+)/favorite", self.favorite),
            ("DELETE", r"/articles/([^/]+)/favorite", self.unfavorite),
            ("GET", r"/articles/([^/]+)/comments", self.list_comments),
            ("POST", r"/articles/([^/]+)/comments", self.add_comment),
            ("DELETE", r"/articles/([^/]+)/comments/(\d+)", self.delete_comment),
        ]

    # --- users -------------------------------------------------------------
    def login(self, viewer, query, body):
        creds = body.get("user", {})
        user = next((u for u in self.users.values() if u["email"] == creds.get("email")), None)
        if user is None or user["password"] != creds.get("password"):
            return 422, {"errors": {"email or password": ["is invalid"]}}
        return 200, {"user": self._user_json(user)}

    def register(self, viewer, query, body):
        data = body.get("user", {})
        username, email, password = data.get("username"), data.get("email"), data.get("password")
        errors = {}
        if not username:
            errors["username"] = ["can't be blank"]
        elif username in self.users:
            errors["username"] = ["has already been taken"]
        if not email:
            errors["email"] = ["can't be blank"]
        elif any(u["email"] == email for u in self.users.values()):
            errors["email"] = ["has already been taken"]
        if not password:
            errors["password"] = ["can't be blank"]
        if errors:
            return 422, {"errors": errors}
        self.users[username] = {"username": username, "email": email, "password": password, "bio": "",
                                "image": IMAGE}
        return 201, {"user": self._user_json(self.users[username])}

    def current_user(self, viewer, query, body):
        if viewer is None:
            return 401, {"errors": {"token": ["is missing"]}}
        return 200, {"user": self._user_json(self.users[viewer])}

    def update_user(self, viewer, query, body):
        if viewer is None:
            return 401, {"errors": {"token": ["is missing"]}}
        user = self.users[viewer]
        for key, value in body.get("user", {}).items():
            if key in ("email", "bio", "image") and value is not None:
                user[key] = value
            if key == "password" and value:
                user["password"] = value
        return 200, {"user": self._user_json(user)}

    def profile(self, viewer, query, body, username):
        if username not in self.users:
            return 404, {"errors": {"profile": ["not found"]}}
        return 200, {"profile": self._profile(username, viewer)}

    def follow(self, viewer, query, body, username):
        if viewer is None:
            return 401, {"errors": {"token": ["is missing"]}}
        self.follows.add((viewer, username))
        return 200, {"profile": self._profile(username, viewer)}

    def unfollow(self, viewer, query, body, username):
        if viewer is None:
            return 401, {"errors": {"token": ["is missing"]}}
        self.follows.discard((viewer, username))
        return 200, {"profile": self._profile(username, viewer)}

    # --- articles ----------------------------------------------------------
    def tags(self, viewer, query, body):
        tags = sorted({t for a in self.articles for t in a["tagList"]})
        return 200, {"tags": tags}

    def _page(self, viewer, query, articles):
        articles = sorted(articles, key=lambda a: a["createdAt"], reverse=True)
        limit, offset = int(query.get("limit", 20)), int(query.get("offset", 0))
        window = articles[offset:offset + limit]
        return 200, {"articles": [self._article_json(a, viewer) for a in window],
                     "articlesCount": len(articles)}

    def list_articles(self, viewer, query, body):
        articles = self.articles
        if "tag" in query:
            articles = [a for a in articles if query["tag"] in a["tagList"]]
        if "author" in query:
            articles = [a for a in articles if a["author"] == query["author"]]
        if "favorited" in query:
            favorited = {s for u, s in self.favorites if u == query["favorited"]}
            articles = [a for a in articles if a["slug"] in favorited]
        return self._page(viewer, query, articles)

    def feed(self, viewer, query, body):
        if viewer is None:
            return 401, {"errors": {"token": ["is missing"]}}
        followed = {f for v, f in self.follows if v == viewer}
        return self._page(viewer, query, [a for a in self.articles if a["author"] in followed])

    def create_article(self, viewer, query, body):
        if viewer is None:
            return 401, {"errors": {"token": ["is missing"]}}
        data = body.get("article", {})
        errors = {k: ["can't be blank"] for k in ("title", "description", "body") if not data.get(k)}
        if errors:
            return 422, {"errors": errors}
        if self._find(slugify(data["title"])):
            return 422, {"errors": {"title": ["must be unique"]}}
        article = self._add_article(viewer, data["title"], data["description"], data["body"],
                                    data.get("tagList", []))
        return 201, {"article": self._article_json(article, viewer)}

    def get_article(self, viewer, query, body, slug):
        article = self._find(slug)
        if article is None:
            return 404, {"errors": {"article": ["not found"]}}
        return 200, {"article": self._article_json(article, viewer)}

    def update_article(self, viewer, query, body, slug):
        article = self._find(slug)
        if article is None:
            return 404, {"errors": {"article": ["not found"]}}
        if article["author"] != viewer:
            return 403, {"errors": {"article": ["forbidden"]}}
        data = body.get("article", {})
        for key in ("title", "description", "body", "tagList"):
            if key in data:
                article[key] = data[key]
        if "title" in data:
            self.comments[slugify(data["title"])] = self.comments.pop(slug)
            article["slug"] = slugify(data["title"])
        article["updatedAt"] = self._now()
        return 200, {"article": self._article_json(article, viewer)}

    def delete_article(self, viewer, query, body, slug):
        article = self._find(slug)
        if article is None:
            return 404, {"errors": {"article": ["not found"]}}
        if article["author"] != viewer:
            return 403, {"errors": {"article": ["forbidden"]}}
        self.articles.remove(article)
        self.comments.pop(slug, None)
        return 200, {}

    def favorite(self, viewer, query, body, slug):
        article = self._find(slug)
        if article is None or viewer is None:
            return 404 if article is None else 401, {"errors": {"article": ["not available"]}}
        self.favorites.add((viewer, slug))
        return 200, {"article": self._article_json(article, viewer)}

    def unfavorite(self, viewer, query, body, slug):
        article = self._find(slug)
        if article is None or viewer is None:
            return 404 if article is None else 401, {"errors": {"article": ["not available"]}}
        self.favorites.discard((viewer, slug))
        return 200, {"article": self._article_json(article, viewer)}

    # --- comments ----------------------------------------------------------
    def _comment_json(self, comment: dict, viewer: str | None) -> dict:
        out = {k: v for k, v in comment.items() if k != "author"}
        out["author"] = self._profile(comment["author"], viewer)
        return out

    def list_comments(self, viewer, query, body, slug):
        if self._find(slug) is None:
            return 404, {"errors": {"article": ["not found"]}}
        return 200, {"comments": [self._comment_json(c, viewer) for c in self.comments[slug]]}

    def add_comment(self, viewer, query, body, slug):
        if self._find(slug) is None:
            return 404, {"errors": {"article": ["not found"]}}
        if viewer is None:
            return 401, {"errors": {"token": ["is missing"]}}
        text = body.get("comment", {}).get("body")
        if not text:
            return 422, {"errors": {"body": ["can't be blank"]}}
        self._comment_id += 1
        stamp = self._now()
        comment = {"id": self._comment_id, "createdAt": stamp, "updatedAt": stamp, "body": text,
                   "author": viewer}
        self.comments[slug].append(comment)
        return 200, {"comment": self._comment_json(comment, viewer)}

    def delete_comment(self, viewer, query, body, slug, comment_id):
        comments = self.comments.get(slug, [])
        comment = next((c for c in comments if c["id"] == int(comment_id)), None)
        if comment is None:
            return 404, {"errors": {"comment": ["not found"]}}
        if comment["author"] != viewer:
            return 403, {"errors": {"comment": ["forbidden"]}}
        comments.remove(comment)
        return 200, {}
