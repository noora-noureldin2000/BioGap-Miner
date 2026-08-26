from __future__ import annotations

import logging
from typing import Any

from bertopic import BERTopic
from hdbscan import HDBSCAN
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
import pandas as pd

from src.models import Paper, TopicCluster, TopicTrend, TrendStatus
from src.config import settings

logger = logging.getLogger(__name__)


class TopicModelingError(Exception):
    """Raised when topic modeling operations fail."""


class TopicModeler:
    """Performs dynamic topic modeling on paper corpora using BERTopic.

    Attributes:
        _embedding_model_name (str): Name of the embedding model.
        _topic_model (BERTopic | None): The fitted BERTopic model.
        _embeddings (Any | None): The embeddings generated for the documents.
    """

    def __init__(self, embedding_model: str = ""):
        """Initializes the TopicModeler.

        Args:
            embedding_model: Optional name of the embedding model. Falls back to settings.
        """
        self._embedding_model_name = embedding_model or settings.embedding_model
        self._topic_model: BERTopic | None = None
        self._embeddings = None

    def fit(self, papers: list[Paper]) -> tuple[list[int], list[TopicCluster]]:
        """Fits the topic model on the provided papers.

        Args:
            papers: A list of Paper objects to model.

        Returns:
            A tuple containing a list of topic assignments and a list of TopicCluster objects.

        Raises:
            TopicModelingError: If BERTopic fitting fails.
        """
        valid_papers = [p for p in papers if p.abstract]
        filtered_count = len(papers) - len(valid_papers)
        
        if filtered_count > 0:
            logger.info("Filtered %d papers with no abstract.", filtered_count)

        if len(valid_papers) < 10:
            logger.warning("Fewer than 10 valid papers. Skipping modeling.")
            return [], []

        docs = [p.abstract for p in valid_papers]

        try:
            embedding_model = SentenceTransformer(self._embedding_model_name)
            umap_model = UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric='cosine')
            hdbscan_model = HDBSCAN(min_cluster_size=15, min_samples=5, metric='euclidean', prediction_data=True)
            vectorizer_model = CountVectorizer(stop_words='english', ngram_range=(1, 2))

            self._topic_model = BERTopic(
                embedding_model=embedding_model,
                umap_model=umap_model,
                hdbscan_model=hdbscan_model,
                vectorizer_model=vectorizer_model
            )

            topics, probs = self._topic_model.fit_transform(docs)
            
            # Reduce outliers
            topics = self._topic_model.reduce_outliers(docs, topics, strategy='embeddings')
            
            topic_info = self._topic_model.get_topic_info()
            
            topic_clusters = []
            for _, row in topic_info.iterrows():
                topic_id = row['Topic']
                if topic_id == -1:
                    continue
                    
                top_terms = {term: weight for term, weight in self._topic_model.get_topic(topic_id)}
                
                # Retrieve representative docs
                repr_docs = row.get('Representative_Docs', [])
                
                cluster = TopicCluster(
                    topic_id=topic_id,
                    top_terms=top_terms,
                    document_count=row['Count'],
                    representative_docs=repr_docs
                )
                topic_clusters.append(cluster)
                
            return topics, topic_clusters
            
        except Exception as e:
            logger.error("Failed to fit topic model: %s", e)
            raise TopicModelingError("BERTopic fit failed") from e

    def topics_over_time(self, papers: list[Paper], time_bins: str = 'yearly') -> list[dict]:
        """Generates topics over time data.

        Args:
            papers: List of Paper objects.
            time_bins: Time binning strategy. Defaults to 'yearly'.

        Returns:
            A list of dictionaries representing topics over time.

        Raises:
            TopicModelingError: If the model has not been fitted or extraction fails.
        """
        if self._topic_model is None:
            logger.error("Called topics_over_time before fit.")
            raise TopicModelingError("Topic model must be fitted before calling topics_over_time.")

        valid_papers = [p for p in papers if p.abstract]
        docs = [p.abstract for p in valid_papers]
        
        # Extract timestamps
        timestamps = []
        for p in valid_papers:
            if p.publication_date:
                timestamps.append(str(p.publication_date))
            elif p.publication_year:
                timestamps.append(f"{p.publication_year}-01-01")
            else:
                timestamps.append("1970-01-01")  # Fallback

        try:
            tot = self._topic_model.topics_over_time(
                docs, timestamps, global_tuning=True, evolution_tuning=True
            )
            return tot.to_dict('records')
        except Exception as e:
            logger.error("Failed to generate topics over time: %s", e)
            raise TopicModelingError("Failed to extract topics over time") from e

    def get_hierarchical_topics(self, docs: list[str]) -> dict:
        """Retrieves hierarchical topics structure.

        Args:
            docs: List of documents.

        Returns:
            Hierarchical topics dictionary.

        Raises:
            TopicModelingError: If model is not fitted or extraction fails.
        """
        if self._topic_model is None:
            logger.error("Called get_hierarchical_topics before fit.")
            raise TopicModelingError("Topic model must be fitted before calling get_hierarchical_topics.")

        try:
            ht = self._topic_model.hierarchical_topics(docs)
            if isinstance(ht, pd.DataFrame):
                return ht.to_dict('records')
            return dict(ht)
        except Exception as e:
            logger.error("Failed to get hierarchical topics: %s", e)
            raise TopicModelingError("Failed to extract hierarchical topics") from e

    def get_topic_info(self) -> list[TopicCluster]:
        """Gets current topic info.

        Returns:
            List of TopicCluster objects.

        Raises:
            TopicModelingError: If model is not fitted.
        """
        if self._topic_model is None:
            logger.error("Called get_topic_info before fit.")
            raise TopicModelingError("Topic model must be fitted before calling get_topic_info.")

        try:
            topic_info = self._topic_model.get_topic_info()
            topic_clusters = []
            for _, row in topic_info.iterrows():
                topic_id = row['Topic']
                if topic_id == -1:
                    continue
                top_terms = [term for term, _ in self._topic_model.get_topic(topic_id)]
                repr_docs = row.get('Representative_Docs', [])
                
                cluster = TopicCluster(
                    topic_id=topic_id,
                    top_terms=top_terms,
                    document_count=row['Count'],
                    representative_docs=repr_docs
                )
                topic_clusters.append(cluster)
            return topic_clusters
        except Exception as e:
            logger.error("Failed to get topic info: %s", e)
            raise TopicModelingError("Failed to extract topic info") from e

    def visualize_topics_over_time(self, topics_over_time_data: list[dict]) -> str:
        """Visualizes topics over time and saves as HTML.

        Args:
            topics_over_time_data: The list of dicts from topics_over_time.

        Returns:
            Path to the saved HTML visualization.

        Raises:
            TopicModelingError: If visualization fails or model is not fitted.
        """
        if self._topic_model is None:
            logger.error("Called visualize_topics_over_time before fit.")
            raise TopicModelingError("Topic model must be fitted before calling visualize_topics_over_time.")

        try:
            # Convert list of dicts back to DataFrame
            tot_df = pd.DataFrame(topics_over_time_data)
            fig = self._topic_model.visualize_topics_over_time(tot_df)
            output_path = "topics_over_time.html"
            fig.write_html(output_path)
            return output_path
        except Exception as e:
            logger.error("Failed to visualize topics over time: %s", e)
            raise TopicModelingError("Visualization failed") from e


class TrendAnalyzer:
    """Analyzes temporal trends in topic modeling results."""

    def compute_velocity(self, topics_over_time: list[dict]) -> dict[int, list[TopicTrend]]:
        """Computes velocity for topics over consecutive time windows.

        Args:
            topics_over_time: List of dicts containing topic time data.

        Returns:
            A dictionary mapping topic IDs to a list of TopicTrend objects.
        """
        if not topics_over_time:
            return {}

        df = pd.DataFrame(topics_over_time)
        trends_map: dict[int, list[TopicTrend]] = {}

        for topic_id, group in df.groupby('Topic'):
            if topic_id == -1:
                continue
                
            sorted_group = group.sort_values('Timestamp')
            timestamps = sorted_group['Timestamp'].tolist()
            frequencies = sorted_group['Frequency'].tolist()
            
            topic_trends = []
            
            if timestamps:
                # Initial baseline window
                topic_trends.append(
                    TopicTrend(
                        topic_id=int(topic_id),
                        time_window=str(timestamps[0]),
                        volume=int(frequencies[0]),
                        velocity=0.0
                    )
                )
                for i in range(1, len(timestamps)):
                    prev_freq = frequencies[i-1]
                    curr_freq = frequencies[i]
                    velocity = float(curr_freq - prev_freq)
                    
                    trend = TopicTrend(
                        topic_id=int(topic_id),
                        time_window=str(timestamps[i]),
                        volume=int(curr_freq),
                        velocity=velocity
                    )
                    topic_trends.append(trend)
                    
            trends_map[int(topic_id)] = topic_trends
            
        return trends_map

    def classify_trends(self, trends: dict[int, list[TopicTrend]], threshold: float | None = None) -> dict[int, list[TopicTrend]]:
        """Classifies trends into TrendStatus based on velocity.

        Args:
            trends: Dictionary mapping topic IDs to lists of TopicTrend objects.
            threshold: Velocity threshold. Falls back to settings.velocity_threshold.

        Returns:
            Updated trends dictionary.
        """
        thresh = threshold if threshold is not None else settings.velocity_threshold

        for topic_id, topic_trends in trends.items():
            all_low_volume = all(t.volume < 3 for t in topic_trends)
            
            for trend in topic_trends:
                if all_low_volume:
                    trend.trend_status = TrendStatus.STAGNANT
                elif trend.velocity > thresh:
                    trend.trend_status = TrendStatus.ACCELERATING
                elif 0 < trend.velocity <= thresh:
                    trend.trend_status = TrendStatus.GROWING
                elif abs(trend.velocity) < 1.0:
                    trend.trend_status = TrendStatus.STABLE
                else:
                    trend.trend_status = TrendStatus.DECLINING
                    
        return trends

    def find_emerging_topics(self, trends: dict[int, list[TopicTrend]], topic_clusters: list[TopicCluster]) -> list[TopicCluster]:
        """Finds emerging topics that have low volume but are accelerating.

        Args:
            trends: Dictionary mapping topic IDs to lists of TopicTrend objects.
            topic_clusters: List of TopicCluster objects.

        Returns:
            List of emerging TopicCluster objects.
        """
        if not topic_clusters:
            return []
            
        counts = [tc.document_count for tc in topic_clusters]
        counts.sort()
        median_count = counts[len(counts) // 2] if counts else 0
        
        emerging = []
        for tc in topic_clusters:
            topic_trends = trends.get(tc.topic_id, [])
            if not topic_trends:
                continue
                
            latest_trend = topic_trends[-1]
            if latest_trend.trend_status == TrendStatus.ACCELERATING and tc.document_count < median_count:
                emerging.append(tc)
                
        return emerging

    def get_all_trends_flat(self, trends: dict[int, list[TopicTrend]]) -> list[TopicTrend]:
        """Flattens the trends dictionary into a single list.

        Args:
            trends: Dictionary mapping topic IDs to lists of TopicTrend objects.

        Returns:
            A flat list of all TopicTrend objects.
        """
        return [trend for topic_trends in trends.values() for trend in topic_trends]
