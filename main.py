from dotenv import load_dotenv
load_dotenv()

import os
import time
import logging
from datetime import datetime
from pathlib import Path

from src.experiments import run_main_comparison, run_alpha_sweep, run_noise_robustness

ROOT_DIR = Path(__file__).resolve().parent


def _parse_list(env_val, cast):
    return [cast(x.strip()) for x in env_val.split(',') if x.strip()]


if __name__ == '__main__':

    datasets = _parse_list(os.environ['DATASETS'], str)
    seeds = _parse_list(os.environ['SEEDS'], int)
    test_size = float(os.environ['TEST_SIZE'])
    experiment = os.environ['EXPERIMENT'].lower()

    alpha_bank = float(os.environ.get('ALPHA_BANK', 10.0))
    alpha_compas = float(os.environ.get('ALPHA_COMPAS', 5.0))
    alpha_per_dataset = {
        'bank_marketing': alpha_bank,
        'compas'        : alpha_compas,
    }

    alphas_sweep = _parse_list(os.environ.get('ALPHAS_SWEEP', '0.1,0.5,1.0,2.0,5.0,10.0,20.0,50.0'), float)
    noise_ratios = _parse_list(os.environ.get('NOISE_RATIOS', '0.0,0.05,0.1,0.15,0.2,0.25,0.3'), float)
    noise_alpha = float(os.environ.get('NOISE_ALPHA', 10.0))

    os.makedirs(ROOT_DIR / 'results' / 'logs', exist_ok=True)
    log_path = ROOT_DIR / 'results' / 'logs' / f'{datetime.now().timestamp()}.log'
    logging.basicConfig(level=logging.INFO, filename=log_path, filemode='a',
                        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)

    logger.info(f"::> PIPELINE INFO:\n\
                Datasets: {datasets}\n\
                Seeds: {seeds}\n\
                Test size: {test_size}\n\
                Experiment: {experiment}\n\
                Alpha per dataset: {alpha_per_dataset}\n\
                Alphas sweep: {alphas_sweep}\n\
                Noise ratios: {noise_ratios}\n\
                ")

    start_time = time.time()

    if experiment == 'main':
        logger.info("::> Initializing Main Comparison...")
        run_main_comparison(
            datasets=datasets, seeds=seeds, test_size=test_size,
            alpha_per_dataset=alpha_per_dataset,
        )

    elif experiment == 'alpha_sweep':
        logger.info("::> Initializing Alpha Sweep...")
        run_alpha_sweep(
            datasets=datasets, seeds=seeds, test_size=test_size,
            alphas=alphas_sweep,
        )

    elif experiment == 'noise':
        logger.info("::> Initializing Noise Robustness...")
        run_noise_robustness(
            datasets=datasets, seeds=seeds, test_size=test_size,
            noise_ratios=noise_ratios, alpha=noise_alpha,
        )

    elif experiment == 'all':
        logger.info("::> Running all experiments end-to-end...")
        run_main_comparison(
            datasets=datasets, seeds=seeds, test_size=test_size,
            alpha_per_dataset=alpha_per_dataset,
        )
        run_alpha_sweep(
            datasets=datasets, seeds=seeds, test_size=test_size,
            alphas=alphas_sweep,
        )
        run_noise_robustness(
            datasets=datasets, seeds=seeds, test_size=test_size,
            noise_ratios=noise_ratios, alpha=noise_alpha,
        )

    else:
        raise ValueError(f"Unknown EXPERIMENT: {experiment}. "
                         f"Choose from: main, alpha_sweep, noise, all.")

    logger.info(f"::> Total time taken for the pipeline: {time.time() - start_time:.2f}s.\n\n\n")
