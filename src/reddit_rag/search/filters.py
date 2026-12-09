"""Search filters, shared by keyword (BM25) and semantic search so both narrow the same way."""

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(frozen=True)
class Filters:
    """Narrow a search. Every field is optional; empty means "no limit".

    Example: only r/developersIndia, October 2026:
        Filters(subreddits=("developersIndia",),
                after=datetime(2026, 10, 1, tzinfo=UTC), before=datetime(2026, 11, 1, tzinfo=UTC))
    """

    subreddits: tuple[str, ...] = ()  # any of these (case doesn't matter)
    flairs: tuple[str, ...] = ()  # any of these post flairs (exact text, e.g. "Career")
    after: datetime | None = None  # created at or after this time
    before: datetime | None = None  # created before this time
    # Normalised copy of `subreddits`: we store subreddit names in lower case
    subreddit_keys: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "subreddit_keys", tuple(s.lower() for s in self.subreddits))
        if self.after and self.before and self.after >= self.before:
            raise ValueError("`after` must be earlier than `before`")


NO_FILTERS = Filters()
