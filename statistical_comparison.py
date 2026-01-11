from scipy.stats import ttest_rel
import pandas as pd


# ------------------------------------------------------------------
# Statistical comparison between latent dimensions (paired test)
# ------------------------------------------------------------------

df = pd.DataFrame(results)

latent_dims = sorted(df["latent_dim"].unique())

stats_rows = []

for i in range(len(latent_dims) - 1):
    d1 = latent_dims[i]
    d2 = latent_dims[i + 1]

    acc1 = df[df["latent_dim"] == d1].sort_values("seed")["logreg_test_accuracy"].values
    acc2 = df[df["latent_dim"] == d2].sort_values("seed")["logreg_test_accuracy"].values

    # Paired t-test across seeds
    t_stat, p_val = ttest_rel(acc1, acc2)

    stats_rows.append({
        "latent_dim_1": d1,
        "latent_dim_2": d2,
        "mean_acc_1": acc1.mean(),
        "mean_acc_2": acc2.mean(),
        "t_statistic": t_stat,
        "p_value": p_val,
    })

stats_df = pd.DataFrame(stats_rows)
stats_df.to_csv(out_dir / "statistical_tests_accuracy.csv", index=False)
