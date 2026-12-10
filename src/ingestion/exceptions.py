"""Specific ingestion/validation failures (each carries a stable machine-readable code)."""


class PDFValidationError(Exception):
    code = "invalid_pdf"


class UnsupportedFileTypeError(PDFValidationError):
    code = "unsupported_extension"


class FileUnreadableError(PDFValidationError):
    code = "unreadable_file"


class EmptyFileError(PDFValidationError):
    code = "empty_file"


class FileTooLargeError(PDFValidationError):
    code = "file_too_large"


class NotAPDFError(PDFValidationError):
    code = "not_a_pdf"


class CorruptedPDFError(PDFValidationError):
    code = "corrupted_pdf"


class EncryptedPDFError(PDFValidationError):
    code = "encrypted_pdf"


class NoPagesError(PDFValidationError):
    code = "no_pages"
