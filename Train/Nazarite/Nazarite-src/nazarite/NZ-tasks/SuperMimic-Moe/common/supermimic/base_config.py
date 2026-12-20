"""Small hierarchical config helper used by the migrated task recipe."""

from copy import deepcopy
import inspect


class BaseConfig:
    """Instantiate nested config classes and expose a serializable dictionary."""

    def __init__(self):
        self._init_member_classes(self)

    @classmethod
    def _init_member_classes(cls, obj):
        for key in dir(obj):
            if key.startswith("__") or key == "__class__":
                continue
            value = getattr(obj, key)
            if inspect.isclass(value):
                instance = value()
                setattr(obj, key, instance)
                cls._init_member_classes(instance)
            elif isinstance(value, (dict, list, set)):
                setattr(obj, key, deepcopy(value))

    def to_dict(self):
        def convert(obj):
            result = {}
            for key in dir(obj):
                if key.startswith("_"):
                    continue
                value = getattr(obj, key)
                if callable(value):
                    continue
                if type(value).__module__ == type(obj).__module__:
                    result[key] = convert(value)
                else:
                    result[key] = value
            return result

        return convert(self)
