from fastapi import FastAPI
from prometheus_fastapi_instrumentator import Instrumentator

from app.api import account, admin, keys, recordings, session, site, webhooks
from app.db import setup_logging
from app.openapi import DESCRIPTION, TAGS
from app.services.errors import UserError

setup_logging()
app = FastAPI(
    title="EEG harmful brain activity",
    description=DESCRIPTION,
    openapi_tags=TAGS,
    docs_url=None,
    redoc_url=None,
)
Instrumentator(should_group_status_codes=False).instrument(app).expose(app, include_in_schema=False)
app.middleware("http")(site.browser_writes_need_the_viewer_origin)
app.middleware("http")(site.security_headers)
app.add_exception_handler(UserError, site.user_error)

for routes in (site, session, account, keys, recordings, webhooks, admin):
    app.include_router(routes.router)
app.webhooks.include_router(webhooks.events)

site.serve_viewer(app)
