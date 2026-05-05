"""Script 03: Verify the IVE/VIX train/val/test split + dataset loading."""

from pathlib import Path

from qm_pdf_trader.data.splits import IVE_VIX_SPLIT
from qm_pdf_trader.data.dataset import PDFSequenceDataset


DATA_ROOT = Path("data/processed/IVE_pdf_daily_logretMedian_uw_nx128_kde")


def main():
    print(f"=== IVE/VIX Split ({DATA_ROOT.name}) ===")
    for name, keys in [
        ("Train", IVE_VIX_SPLIT.train_months),
        ("Val", IVE_VIX_SPLIT.val_months),
        ("Test", IVE_VIX_SPLIT.test_months),
    ]:
        ds = PDFSequenceDataset(DATA_ROOT, keys, context_len=24, horizon=1)
        print(f"  {name}: years={keys[0]}..{keys[-1]}, "
              f"windows={len(ds.pdfs)}, samples={len(ds)}, "
              f"nx={ds.pdfs.shape[1]}, dx={ds.dx:.6f}")

    train_ds = PDFSequenceDataset(DATA_ROOT, IVE_VIX_SPLIT.train_months,
                                  context_len=24, horizon=1)
    sample = train_ds[0]
    print(f"\n=== Sample batch shapes ===")
    print(f"  x_pdfs: {sample['x_pdfs'].shape}")
    print(f"  y_pdfs: {sample['y_pdfs'].shape}")
    print(f"  x_medians: {sample['x_medians'].shape}")
    print(f"  x_time_feats: {sample['x_time_feats'].shape}")
    print(f"  x_grid: {sample['x_grid'].shape}  dx: {sample['dx']:.6f}")
    print(f"  anchors: {sample['anchors'].shape}")

    print(f"\n=== Curriculum horizon test ===")
    for h in [1, 5, 20]:
        train_ds.set_horizon(h)
        print(f"  horizon={h}: samples={len(train_ds)}")

    print("\nSplit verification complete.")


if __name__ == "__main__":
    main()
