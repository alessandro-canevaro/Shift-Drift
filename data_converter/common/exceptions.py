# ------------------------------------------------------------------------
# Shift & Drift: A Zero-Shot Benchmark for Generalizable and Robust
# Autonomous Driving Motion Planning
# Copyright (c) 2026 Alessandro Canevaro. All Rights Reserved.
# ------------------------------------------------------------------------

class ConverterError(Exception):
    pass


class MapConversionError(ConverterError):
    pass


class RouteGenerationError(ConverterError):
    pass


class DataValidationError(ConverterError):
    pass
