class UserError(Exception):
    status_code = 422
    headers: dict | None = None


class Rejected(UserError):
    pass


class InvalidUpload(UserError):
    pass


class ProcessingError(UserError):
    pass


class Unauthorized(UserError):
    status_code = 401


class Forbidden(UserError):
    status_code = 403


class NotFound(UserError):
    status_code = 404


class Conflict(UserError):
    status_code = 409


class TooLarge(UserError):
    status_code = 413


class TooMany(UserError):
    status_code = 429

    def __init__(self, message: str, retry_after: int | None = None):
        super().__init__(message)
        if retry_after:
            self.headers = {"Retry-After": str(retry_after)}
