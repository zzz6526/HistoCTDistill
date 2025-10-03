# !/usr/bin/env python

from __future__ import print_function

import argparse
from collections import OrderedDict
import csv
from datetime import datetime
import logging
from multiprocessing import cpu_count, Pool
import os
import shutil
import threading

import SimpleITK as sitk

import radiomics
from radiomics.featureextractor import RadiomicsFeatureExtractor

parser = argparse.ArgumentParser(description='Radiomics Feature Extraction')
parser.add_argument('--data_root_dir', type=str, default=None)
parser.add_argument('--no_auto_skip', default=False, action='store_true')
parser.add_argument('--config', type=str, default='exampleCT.yaml')
parser.add_argument('--pad', action='store_true', default=False, help='if the image needs to be padded')
args = parser.parse_args()

threading.current_thread().name = 'Main'

# File variables
SAVE_DIR = os.path.join(args.data_root_dir, 'radiomics_features')  # Root directory of the script
os.makedirs(SAVE_DIR, exist_ok=True)  # Create directory for output files
PARAMS = os.path.join('scripts', 'radiomics', args.config)  # Parameter file
LOG = os.path.join(SAVE_DIR, 'log.txt')  # Location of output log file
CT_ROOT = os.path.join(args.data_root_dir, 'ct')  # Root directory of CT data
INPUTCSV = os.path.join(args.data_root_dir, 'processed.csv')  # Input CSV file

# Parallel processing variables
TEMP_DIR = '_TEMP'
REMOVE_TEMP_DIR = False  # Remove temporary directory when results have been successfully stored into 1 file
NUM_OF_WORKERS = cpu_count() - 1  # Number of processors to use, keep one processor free for other work
if NUM_OF_WORKERS < 1:  # in case only one processor is available, ensure that it is used
    NUM_OF_WORKERS = 1
HEADERS = None  # headers of all extracted features

# Assumes the input CSV has at least 2 columns: "Image" and "Mask"
# These columns indicate the location of the image file and mask file, respectively
# Additionally, this script uses 2 additonal Columns: "Patient" and "Reader"
# These columns indicate the name of the patient (i.e. the image), the reader (i.e. the segmentation), if
# these columns are omitted, a value is automatically generated ("Patient" = "Pt <Pt_index>", "Reader" = "N/A")

# Assumes the following relative paths to this script:
# - Same folder (ROOT): Params.yaml (settings), input.csv (input csv file)
# Creates a log file in the root folder

# Set up logging
################

rLogger = radiomics.logger
logHandler = logging.FileHandler(filename=LOG, mode='a')
logHandler.setLevel(logging.INFO)
logHandler.setFormatter(logging.Formatter('%(levelname)-.1s: (%(threadName)s) %(name)s: %(message)s'))
rLogger.addHandler(logHandler)


# Define filter that allows messages from specified filter and level INFO and up, and level WARNING and up from other
# loggers.
class info_filter(logging.Filter):
    def __init__(self, name):
        super(info_filter, self).__init__(name)
        self.level = logging.WARNING

    def filter(self, record):
        if record.levelno >= self.level:
            return True
        if record.name == self.name and record.levelno >= logging.INFO:
            return True
        return False


# Adding the filter to the first handler of the radiomics logger limits the info messages on the output to just those
# from radiomics.batch, but warnings and errors from the entire library are also printed to the output. This does not
# affect the amount of logging stored in the log file.
outputhandler = rLogger.handlers[0]  # Handler printing to the output
outputhandler.setFormatter(logging.Formatter('[%(asctime)-.19s] (%(threadName)s) %(name)s: %(message)s'))
outputhandler.setLevel(logging.INFO)  # Ensures that INFO messages are being passed to the filter
outputhandler.addFilter(info_filter('radiomics.batch'))

logging.getLogger('radiomics.batch').debug('Logging init')


def run(case):
    global PARAMS, SAVE_DIR, TEMP_DIR, CT_ROOT
    ptLogger = logging.getLogger('radiomics.batch')

    feature_vector = OrderedDict(case)
    success_files = os.path.join(SAVE_DIR, TEMP_DIR, f'features_{case["case_id"]}.csv')
    fail_filename = os.path.join(SAVE_DIR, TEMP_DIR, f'fail_{case["case_id"]}.csv')

    try:
        # set thread name to patient name
        threading.current_thread().name = case['case_id']

        if os.path.isfile(success_files) or os.path.isfile(fail_filename):
            ptLogger.info('Patient %s already processed...', case['case_id'])

        else:
            t = datetime.now()

            ct_dir = os.path.join(CT_ROOT, case['ct'])
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames(reader.GetGDCMSeriesFileNames(ct_dir))
            image = reader.Execute()
            mask = sitk.ReadImage(os.path.join(ct_dir, "Untitled.nii.gz"))
            if args.pad:
                image = sitk.ConstantPad(image, (0, 0, 3), (0, 0, 3), 0)
                mask = sitk.ConstantPad(mask, (0, 0, 3), (0, 0, 3), 0)

            label = case.get('Label', None)  # Optional

            # Instantiate Radiomics Feature extractor

            extractor = RadiomicsFeatureExtractor(PARAMS)

            # Extract features
            feature_vector.update(extractor.execute(image, mask, label=label))

            # Store results in temporary separate files to prevent write conflicts
            # This allows for the extraction to be interrupted. Upon restarting, already processed cases are found in the
            # TEMP_DIR directory and loaded instead of re-extracted
            with open(success_files, 'w') as fp:
                writer = csv.DictWriter(fp, fieldnames=list(feature_vector.keys()), lineterminator='\n')
                writer.writeheader()
                writer.writerow(feature_vector)

            # Display message

            delta_t = datetime.now() - t

            ptLogger.info('Patient %s processed in %s', case['case_id'], delta_t)

    except Exception as e:
        ptLogger.error('Feature extraction failed!', exc_info=True)
        feature_vector['Error'] = str(e)
        with open(fail_filename, 'w') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(feature_vector.keys()), lineterminator='\n')
            writer.writeheader()
            writer.writerow(feature_vector)


if __name__ == '__main__':
    logger = logging.getLogger('radiomics.batch')

    # Ensure the entire extraction is handled on 1 thread
    #####################################################

    sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)

    # Set up the pool processing
    ############################

    logger.info('pyradiomics version: %s', radiomics.__version__)
    logger.info('Loading CSV...')

    # Extract List of cases
    cases = []
    try:
        with open(INPUTCSV, 'r') as inFile:
            cr = csv.DictReader(inFile, lineterminator='\n')
            cases = []
            for row_idx, row in enumerate(cr, start=1):
                # If not included, add a "Patient" and "Reader" column.
                if row['ct'] is not None:
                    cases.append(row)

    except Exception:
        logger.error('CSV READ FAILED', exc_info=True)

    logger.info('Loaded %d jobs', len(cases))

    # Make output directory if necessary
    if not os.path.isdir(os.path.join(SAVE_DIR, TEMP_DIR)):
        logger.info('Creating temporary output directory %s', os.path.join(SAVE_DIR, TEMP_DIR))
        os.mkdir(os.path.join(SAVE_DIR, TEMP_DIR))

    # Start parallel processing
    ###########################

    logger.info('Starting parralel pool with %d workers out of %d CPUs', NUM_OF_WORKERS, cpu_count())
    # Running the Pool
    pool = Pool(NUM_OF_WORKERS)
    pool.map(run, cases)

    try:
        files = os.listdir(os.path.join(SAVE_DIR, TEMP_DIR))
        success_files = [f for f in files if f.startswith('features_')]
        fail_files = [f for f in files if f.startswith('fail_')]

        for _files, output_file in [(success_files, 'radiomics_features.csv'), (fail_files, 'failed.csv')]:
            all_results = []
            for f in _files:
                with open(os.path.join(SAVE_DIR, TEMP_DIR, f), 'r') as fp:
                    reader = csv.reader(fp)
                    headers = next(reader)
                    values = next(reader)
                    all_results.append(OrderedDict(zip(headers, values)))
            # Store all results into 1 file
            with open(os.path.join(SAVE_DIR, output_file), mode='w') as fp:
                writer = csv.DictWriter(fp,
                                        fieldnames=list(all_results[0].keys()),
                                        restval='',
                                        extrasaction='raise',
                                        # raise error when a case contains more headers than first case
                                        lineterminator='\n')
                writer.writeheader()
                writer.writerows(all_results)

        if REMOVE_TEMP_DIR:
            logger.info('Removing temporary directory %s (contains individual case results files)',
                        os.path.join(SAVE_DIR, TEMP_DIR))
            shutil.rmtree(os.path.join(SAVE_DIR, TEMP_DIR))
    except Exception:
        logger.error('Error storing results into single file!', exc_info=True)
