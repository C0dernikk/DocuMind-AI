import logging
import sys

# ==============================================================================
# PIPELINE STEP: SYSTEM LOGGING
# ------------------------------------------------------------------------------
# In production systems, logging is critical to monitor operations, debug issues,
# and understand how the RAG pipeline is processing documents and serving queries.
# We establish a standard console logger formatted with timestamps and severity levels.
# ==============================================================================

def get_logger(name: str) -> logging.Logger:
    """
    Initializes and returns a configured logger for tracking execution trace.
    """
    logger = logging.getLogger(name)
    
    # Avoid duplicate handlers if the logger is already initialized
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Format string: Timestamp | Severity Level | Module Name | Message
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        
        # Configure output handler (Standard Out)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # Optional: Add a file handler for persistence
        # file_handler = logging.FileHandler("app.log")
        # file_handler.setFormatter(formatter)
        # logger.addHandler(file_handler)
        
    return logger
