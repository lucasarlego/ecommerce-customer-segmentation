from src.data.eda import run_eda
from src.data.make_dataset import main as make_dataset
from src.features.build_features import main as build_features
from src.models.clustering import train_clustering, train_clustering_improved
from src.models.monitoring import build_drift_report
from src.models.recommender import train_recommender


def main() -> None:
    run_eda()
    make_dataset()
    build_features()
    train_clustering()
    train_clustering_improved()
    train_recommender()
    build_drift_report()


if __name__ == "__main__":
    main()
