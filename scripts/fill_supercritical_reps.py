import concurrent.futures
import os
import subprocess

OUT_DIR = "output/S2/boundary_sweep_T200.0-runs_rho1.0"
TARGETS = [
    (0.055, 1.75),
    (0.055, 1.83),
    (0.080, 1.60),
    (0.080, 1.75),
    (0.080, 1.83),
]


def run_one(args):
  sc0, beta, rep = args
  out_path = os.path.join(
      OUT_DIR,
      f"n3000_beta{beta}_rho1_eta1_gamma1_sd00.1424_sd10.0291_sc0{sc0}_sc10.0412_p10.03_p000.2_p010.1_p110.2_t_max200_sample_delta0.5_r{rep}.csv",
  )
  if os.path.exists(out_path):
    return
  cmd = [
        "./target/release/netcoevolve",
        "--n",
        "3000",
        "--beta",
        str(beta),
        "--rho",
        "1",
        "--eta",
        "1",
        "--gamma",
        "1",
        "--sd0",
        "0.1424",
        "--sd1",
        "0.0291",
        "--sc0",
        str(sc0),
        "--sc1",
        "0.0412",
        "--p1",
        "0.03",
        "--p00",
        "0.2",
        "--p01",
        "0.1",
        "--p11",
        "0.2",
        "--t_max",
        "120",
        "--sample_delta",
        "0.5",
        "--output",
        out_path,
    ]
  subprocess.run(cmd, check=True)


if __name__ == "__main__":
  jobs = [
      (sc0, beta, rep) for sc0, beta in TARGETS for rep in range(6, 31)
  ]  # 25 extra unconditional repeats
  with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
    list(ex.map(run_one, jobs))
  print("Done!")