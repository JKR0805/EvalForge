"""Exception hierarchy."""


class EvalForgeError(Exception):
    """Base class."""


class DatasetError(EvalForgeError): ...


class SchemaError(DatasetError): ...


class DuplicateIdError(DatasetError): ...


class DanglingQrelError(DatasetError): ...


class SealError(DatasetError): ...


class ConfigError(EvalForgeError): ...


class RunExistsError(EvalForgeError): ...


class RunNotFoundError(EvalForgeError): ...


class DatasetMismatchError(EvalForgeError): ...


class DirtyBaselineError(EvalForgeError): ...
