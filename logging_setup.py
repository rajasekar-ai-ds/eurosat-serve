from contextvars import ContextVar
import logging
from datetime import datetime, timezone
import json

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat()
        level = record.levelname
        logger_name = record.name
        message = record.getMessage()
        extra_fields = getattr(record, "fields", {})
        log_dict = {'request_id': request_id_var.get(), 'ts': timestamp, 'level': level, 'logger': logger_name,
             'msg': message, "fields": extra_fields}
        if record.exc_info:
            log_dict['exc_info'] = self.formatException(record.exc_info)
        return json.dumps(log_dict, default=str)


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logging.basicConfig(level=level, handlers=[handler], force=True)

