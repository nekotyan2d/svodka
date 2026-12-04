import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from io import BytesIO
from pathlib import Path
from threading import Barrier, Event
from time import monotonic, sleep
from unittest.mock import patch
from uuid import uuid4

from ml.contradictions.__main__ import process_one as process_contradiction, version_for_story
from ml.embeddings.__main__ import store_embedding
from ml.embeddings.encoder import DIMENSIONS, VERSION, EmbeddingEncoder
from ml.quality.__main__ import store_quality
from ml.quality.scorer import QualityScorer
from ml.stories.__main__ import process_one as process_story, version_for
from ml.topics.bootstrap import canonical_url
from ml.topics.review import REGISTRY, load_registry
from ml.topics.rss import fetch as fetch_rss
from ml.topics.service import TopicResolver, pipeline_version as topic_version, publish_registry, store_topics
from ml.worker import service as news_worker
from ml.worker import queue
from ml.worker.entities import EntityExtractor
from ml.worker.paths import MODEL_DIR
from psycopg2 import connect, sql


class GeographyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.extract = EntityExtractor()

    def test_event_and_mention_have_separate_roles(self):
        result = self.extract("В Москве сообщили о пожаре в Минске", "")
        self.assertEqual(result["event_country_codes"], ["BY"])
        self.assertEqual([place["role"] for place in result["locations"]], ["mention", "event"])

    def test_offset_and_normalized_name(self):
        title = "Яндекс открыл офис в Минске"
        result = self.extract(title, "")
        self.assertEqual([entity["kind"] for entity in result["entities"]], ["organization", "location"])
        for entity in result["entities"]:
            self.assertEqual(title[entity["start"]:entity["end"]], entity["text"])
        self.assertEqual(result["entities"][-1]["normalized"], "Минск")

    def test_ambiguous_place_needs_a_qualifier(self):
        resolve = self.extract.gazetteer.resolve
        self.assertEqual(resolve("Париже", "Париж", "")["resolution"], "ambiguous")
        self.assertEqual(resolve("Париже", "Париж", " (Франция)")["geonames_id"], 2988507)
        self.assertIsNone(resolve("Минске", "Минск", " (Франция)")["country_code"])

    def test_country_and_city(self):
        result = self.extract("В Нижнем Новгороде открылась выставка", "В Беларуси прошёл фестиваль.")
        self.assertEqual(result["event_country_codes"], ["BY", "RU"])

    def test_expanded_snapshot_resolves_regions_and_small_settlements(self):
        examples = (
            ("В Московской области открылся новый музей", "RU", "ADM1"),
            ("В Приморском крае открылась выставка", "RU", "ADM1"),
            ("В Баварии открылся новый музей", "DE", "ADM1"),
            ("В посёлке Териберка прошёл фестиваль", "RU", "PPL"),
            ("Масштабную модернизацию больницы провели в Хабаровском крае", "RU", "ADM1"),
        )
        for title, country, feature_code in examples:
            with self.subTest(title=title):
                result = self.extract(title, "")
                self.assertEqual(result["event_country_codes"], [country])
                self.assertEqual(result["locations"][0]["feature_code"], feature_code)

    def test_small_homonym_can_override_capital_with_explicit_context(self):
        resolve = self.extract.gazetteer.resolve
        self.assertEqual(resolve("Минске", "Минск", "")["geonames_id"], 625144)
        self.assertEqual(resolve("Минске", "Минск", " (Россия)")["geonames_id"], 1498696)
        self.assertEqual(resolve("Минске", "Минск", "", rural=True)["geonames_id"], 1498696)

    def test_hyphenated_places_normalize_and_resolve(self):
        examples = (
            ("В Ростове-на-Дону открыли мост", "Ростов-на-Дону", ["RU"], "resolved"),
            ("В Санкт-Петербурге (Россия) открылась выставка", "Санкт-Петербург", ["RU"], "ambiguous"),
            ("В Нью-Йорке (США) прошёл форум", "Нью-Йорк", ["US"], "ambiguous"),
        )
        for title, normalized, countries, resolution in examples:
            with self.subTest(title=title):
                result = self.extract(title, "")
                self.assertEqual(result["entities"][0]["normalized"], normalized)
                self.assertEqual(result["locations"][0]["resolution"], resolution)
                self.assertEqual(result["event_country_codes"], countries)


class QueueFailureHandlingTests(unittest.TestCase):
    def test_stories_and_contradictions_fail_job_on_finish_error(self):
        fake_job = {"id": 42, "article_id": 7, "article_revision": 1, "attempts": 1,
                    "title": "Заголовок", "description": ""}
        for runner in (
            lambda: process_story(object(), "topics-v1", "stories-v1"),
            lambda: process_contradiction(object(), "stories-v1", "contradictions-v1"),
        ):
            with patch.object(queue, "claim", return_value=fake_job), \
                 patch.object(queue, "finish", side_effect=RuntimeError("boom")), \
                 patch.object(queue, "fail") as fail_mock:
                self.assertTrue(runner())
                fail_mock.assert_called_once()
                self.assertIsInstance(fail_mock.call_args.args[2], RuntimeError)


@unittest.skipUnless(os.environ.get("WORKER_TEST_DSN"), "set WORKER_TEST_DSN for PostgreSQL tests")
class QueueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dsn = os.environ["WORKER_TEST_DSN"]
        cls.analyze = news_worker.Analyzer(MODEL_DIR)
        cls.version = cls.analyze.version

    def setUp(self):
        self.schema = "worker_test_" + uuid4().hex
        self.connection = connect(self.dsn)
        self.addCleanup(self.connection.close)
        with self.connection.cursor() as cur:
            cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        self.connection.commit()
        self.addCleanup(self.drop_schema)
        self.set_search_path(self.connection)
        migration = Path(__file__).resolve().parents[1] / "sql/001_news_worker.sql"
        with self.connection.cursor() as cur:
            cur.execute(migration.read_text(encoding="utf-8"))
        self.connection.commit()

    def set_search_path(self, conn):
        with conn, conn.cursor() as cur:
            cur.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))

    def drop_schema(self):
        self.connection.rollback()
        with self.connection, self.connection.cursor() as cur:
            cur.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(self.schema)))

    def query(self, query, args=()):
        with self.connection, self.connection.cursor() as cur:
            cur.execute(query, args)
            return cur.fetchall() if cur.description else None

    def enqueue(self, max_attempts=3):
        with self.connection, self.connection.cursor() as cur:
            cur.execute("INSERT INTO articles(title) VALUES ('Яндекс открыл офис в Минске') RETURNING id")
            article_id, = cur.fetchone()
            cur.execute("""
                INSERT INTO processing_jobs(article_id, article_revision, pipeline_version, max_attempts)
                VALUES (%s, 1, %s, %s) RETURNING id
            """, (article_id, self.version, max_attempts))
            job_id, = cur.fetchone()
        return article_id, job_id

    def test_real_model_saves_enrichment_and_hides_stale_revision(self):
        article_id, job_id = self.enqueue()
        self.assertTrue(news_worker.process_one(self.connection, type(self).analyze))
        rows = self.query("""
            SELECT categories, entities, locations, event_country_codes
            FROM current_article_enrichment WHERE job_id = %s
        """, (job_id,))
        ((categories, entities, locations, countries),) = rows
        self.assertIn("business", categories)
        self.assertEqual(entities[0]["text"], "Яндекс")
        self.assertEqual(locations[0]["geonames_id"], 625144)
        self.assertEqual(countries, ["BY"])
        self.assertFalse(news_worker.process_one(self.connection, type(self).analyze))
        self.query("UPDATE articles SET content_revision = 2 WHERE id = %s", (article_id,))
        self.assertEqual(self.query("SELECT job_id FROM current_article_enrichment"), [])

    def test_claim_skips_locked_job_and_fences_old_attempt(self):
        _, job_id = self.enqueue()
        _, next_job_id = self.enqueue()
        locker = connect(self.dsn)
        self.addCleanup(locker.close)
        self.set_search_path(locker)
        with locker.cursor() as cur:
            cur.execute("SELECT id FROM processing_jobs WHERE id = %s FOR UPDATE", (job_id,))
            self.assertEqual(news_worker.claim(self.connection, self.version)["id"], next_job_id)
        locker.commit()

        old = news_worker.claim(self.connection, self.version)
        self.assertEqual(old["id"], job_id)
        self.query("UPDATE processing_jobs SET lease_until = clock_timestamp() WHERE id = %s", (job_id,))
        new = news_worker.claim(self.connection, self.version)
        self.assertEqual(new["attempts"], old["attempts"] + 1)
        result = dict(model_version="test", taxonomy_version="2", categories={}, entities=[],
                      locations=[], event_country_codes=[])
        self.assertFalse(news_worker.finish(self.connection, old, result))
        self.assertTrue(news_worker.finish(self.connection, new, result))
        self.assertIsNone(news_worker.claim(self.connection, self.version))
        self.assertEqual(self.query("SELECT categories FROM current_article_enrichment"), [({},)])

    def test_failures_back_off_and_end_after_final_attempt(self):
        _, job_id = self.enqueue(max_attempts=2)
        job = news_worker.claim(self.connection, self.version)
        news_worker.fail(self.connection, job, ValueError("invalid input"))
        self.assertIsNone(news_worker.claim(self.connection, self.version))
        self.query("UPDATE processing_jobs SET available_at = clock_timestamp() WHERE id = %s", (job_id,))
        job = news_worker.claim(self.connection, self.version)
        news_worker.fail(self.connection, job, ValueError("invalid input"))
        self.assertEqual(self.query("SELECT status, last_error FROM processing_jobs"),
                         [("failed", "ValueError: invalid input")])

    def test_edit_during_processing_supersedes_job(self):
        article_id, job_id = self.enqueue()
        job = news_worker.claim(self.connection, self.version)
        self.query("UPDATE articles SET content_revision = 2 WHERE id = %s", (article_id,))
        self.assertFalse(news_worker.finish(self.connection, job, {}))
        self.assertEqual(self.query("SELECT status FROM processing_jobs WHERE id = %s", (job_id,)),
                         [("superseded",)])

    def test_embeddings_and_categories_claim_independent_jobs(self):
        if not self.query("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"):
            self.skipTest("PostgreSQL requires pgvector for the embedding migration")
        migration = Path(__file__).resolve().parents[1] / "sql/002_article_embeddings.sql"
        self.query(migration.read_text(encoding="utf-8"))
        article_id, classification_job_id = self.enqueue()
        self.query("""
            INSERT INTO processing_jobs(article_id, article_revision, pipeline_version)
            VALUES (%s, 1, %s)
        """, (article_id, VERSION))
        job = queue.claim(self.connection, VERSION)
        self.assertNotEqual(job["id"], classification_job_id)
        self.assertTrue(queue.finish(self.connection, job, [1.0] + [0.0] * (DIMENSIONS - 1), store_embedding))
        self.assertEqual(self.query("SELECT status FROM processing_jobs WHERE id = %s", (classification_job_id,)),
                         [("pending",)])
        self.assertEqual(self.query("SELECT article_id, public.vector_dims(embedding) FROM current_article_embedding"),
                         [(article_id, DIMENSIONS)])
        self.query("UPDATE articles SET content_revision = 2 WHERE id = %s", (article_id,))
        self.assertEqual(self.query("SELECT article_id FROM current_article_embedding"), [])

    def test_quality_keeps_its_own_result_for_the_current_revision(self):
        migration = Path(__file__).resolve().parents[1] / "sql/003_article_quality.sql"
        self.query(migration.read_text(encoding="utf-8"))
        article_id, classification_job_id = self.enqueue()
        self.query("UPDATE articles SET title = %s WHERE id = %s",
                   ("Вы не поверите, что произошло дальше", article_id))
        scorer = QualityScorer()
        for version in (VERSION, scorer.version):
            self.query("""
                INSERT INTO processing_jobs(article_id, article_revision, pipeline_version)
                VALUES (%s, 1, %s)
            """, (article_id, version))
        self.assertTrue(queue.process_one(self.connection, scorer, store_quality))
        self.assertFalse(queue.process_one(self.connection, scorer, store_quality))
        self.assertEqual(self.query("""
            SELECT article_id, pipeline_version, clickbait_score, sensationalism_score
            FROM current_article_quality
        """), [(article_id, scorer.version, 1.0, 0.0)])
        self.assertEqual(self.query("""
            SELECT count(*) FROM processing_jobs WHERE article_id = %s AND status = 'pending'
        """, (article_id,)), [(2,)])
        self.assertEqual(self.query("SELECT status FROM processing_jobs WHERE id = %s", (classification_job_id,)),
                         [("pending",)])
        self.query("UPDATE articles SET content_revision = 2 WHERE id = %s", (article_id,))
        self.assertEqual(self.query("SELECT article_id FROM current_article_quality"), [])

    def test_rss_to_feed_with_real_models(self):
        if not self.query("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"):
            self.skipTest("PostgreSQL requires pgvector for the RSS-to-feed test")
        for migration in sorted((Path(__file__).resolve().parents[1] / "sql").glob("*.sql")):
            if migration.name != "001_news_worker.sql":
                self.query(migration.read_text(encoding="utf-8"))
        self.query("ALTER TABLE articles ADD COLUMN canonical_url text UNIQUE")
        registry, aliases = load_registry(REGISTRY)
        publish_registry(self.connection, registry, aliases)
        encoder = EmbeddingEncoder()
        topics = TopicResolver(registry, aliases, encoder=encoder)
        quality = QualityScorer()
        stories = version_for(topics.version)
        contradictions = version_for_story(stories)
        versions = (self.version, encoder.version, quality.version, topics.version, stories, contradictions)

        def ingest(rows):
            with self.connection, self.connection.cursor() as cur:
                for row in rows:
                    cur.execute("""
                        INSERT INTO articles (canonical_url, title, description, published_at)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (canonical_url) DO UPDATE SET
                            title = excluded.title, description = excluded.description,
                            published_at = excluded.published_at, content_revision = articles.content_revision + 1
                        WHERE (articles.title, articles.description, articles.published_at)
                            IS DISTINCT FROM (excluded.title, excluded.description, excluded.published_at)
                        RETURNING id, content_revision
                    """, (canonical_url(row["url"]), row["title"], row["description"], row["published_at"]))
                    saved = cur.fetchone()
                    if saved:
                        cur.executemany("""
                            INSERT INTO processing_jobs (article_id, article_revision, pipeline_version)
                            VALUES (%s, %s, %s) ON CONFLICT DO NOTHING
                        """, [(*saved, version) for version in versions])

        def feed():
            return self.query("""
                SELECT a.id, s.story_id
                FROM articles AS a
                LEFT JOIN current_story_articles AS s ON s.article_id = a.id AND s.pipeline_version = %s
                LEFT JOIN current_story_previews AS p ON p.story_id = s.story_id
                WHERE NOT a.hidden AND (s.story_id IS NULL OR p.article_id = a.id)
                ORDER BY a.id
            """, (stories,))

        def drain(runner, expected):
            for _ in range(expected):
                self.assertTrue(runner(self.connection))
            self.assertFalse(runner(self.connection))

        process_story_job = partial(process_story, topics_version=topics.version, version=stories)
        process_contradiction_job = partial(process_contradiction, stories_version=stories, version=contradictions)
        phases = (
            partial(news_worker.process_one, analyze=type(self).analyze),
            partial(queue.process_one, analyze=encoder, store_result=store_embedding),
            partial(queue.process_one, analyze=quality, store_result=store_quality),
            partial(queue.process_one, analyze=topics, store_result=store_topics),
            process_story_job,
            process_contradiction_job,
        )
        rss = (Path(__file__).parent / "fixtures/pipeline.rss").read_bytes()
        with patch("ml.topics.rss.urlopen", return_value=BytesIO(rss)):
            rows, stats = fetch_rss(("fixture", "https://fixture.example/rss"))
        self.assertEqual(stats["items"], 3)
        self.assertEqual("".join(rows[0]["description"].split()),
                         "3декабря2026годаБанкРоссииустановилключевуюставкунауровне10%.")
        self.assertEqual(rows[2]["description"], "")
        ingest(rows)
        ingest([rows[0] | {"url": "https://economy.example/central-bank?utm_medium=rss"}, *rows[1:]])
        self.assertEqual(self.query("SELECT count(*) FROM processing_jobs"), [(18,)])
        ids = [row[0] for row in self.query("SELECT id FROM articles ORDER BY id")]
        self.assertEqual(len(ids), 3)
        self.assertEqual(feed(), [(key, None) for key in ids])
        self.assertFalse(process_story_job(self.connection))
        self.assertFalse(process_contradiction_job(self.connection))
        drain(phases[1], 3)
        self.assertFalse(process_story_job(self.connection))
        for index in (0, 2, 3):
            drain(phases[index], 3)
        self.assertEqual(self.query("SELECT count(*) FROM current_article_topics WHERE topic_id = 'key-rate'"), [(3,)])
        drain(process_story_job, 3)
        drain(process_contradiction_job, 3)
        self.assertEqual(self.query("SELECT status, count(*) FROM processing_jobs GROUP BY status"), [("done", 18)])
        members = self.query("""
            SELECT s.article_id, s.story_id, s.match_reason FROM current_story_articles AS s ORDER BY s.article_id
        """)
        self.assertEqual(len(members), 3)
        rate_story = members[0][1]
        mortgage_story = members[2][1]
        self.assertNotEqual(rate_story, mortgage_story)
        self.assertEqual(members, [(ids[0], rate_story, "separate_event"),
                                   (ids[1], rate_story, "direct_topic"), (ids[2], mortgage_story, "separate_event")])
        cards = feed()
        self.assertEqual(len(cards), 2)
        self.assertIn(cards[0][0], ids[:2])
        self.assertEqual(cards[0][1], rate_story)
        self.assertEqual(cards[1], (ids[2], mortgage_story))
        self.assertEqual(self.query("SELECT count(*) FROM current_article_embedding"), [(3,)])
        self.assertEqual(self.query("SELECT count(*) FROM current_article_quality"), [(3,)])
        self.assertEqual(self.query("SELECT count(*) FROM current_article_enrichment"), [(3,)])
        self.assertEqual(self.query("SELECT status FROM current_article_contradictions"), [("possible_conflict",)])
        preview = cards[0][0]
        other_member = next(key for key in ids[:2] if key != preview)
        self.query("UPDATE articles SET hidden = true WHERE id = %s", (preview,))
        self.assertEqual(feed(), [(other_member, rate_story), (ids[2], mortgage_story)])
        self.assertEqual(self.query("SELECT status FROM current_article_contradictions"), [])
        self.query("UPDATE articles SET hidden = false WHERE id = %s", (preview,))

        revised = rows[1] | {"title": "Аэропорт Пулково приостановил прием и выпуск рейсов",
                             "description": "В Санкт-Петербурге ввели временные ограничения на прием самолетов."}
        ingest([revised])
        self.assertEqual(self.query("SELECT content_revision FROM articles WHERE id = %s", (ids[1],)), [(2,)])
        for view in ("current_article_enrichment", "current_article_embedding", "current_article_quality",
                     "current_article_topics", "current_story_articles"):
            self.assertEqual(self.query(f"SELECT count(*) FROM {view} WHERE article_id = %s", (ids[1],)), [(0,)])
        self.assertEqual(self.query("SELECT status FROM current_article_contradictions"), [])
        self.assertIn((ids[1], None), feed())
        self.assertEqual(len(feed()), 3)
        for phase in phases:
            drain(phase, 1)
        self.assertEqual(self.query("SELECT status, count(*) FROM processing_jobs GROUP BY status"), [("done", 24)])
        self.assertEqual(self.query("""
            SELECT topic_id FROM current_article_topics WHERE article_id = %s AND topic_id = 'airport-disruptions'
        """, (ids[1],)), [("airport-disruptions",)])
        self.assertNotIn((ids[1], None), feed())
        self.assertEqual(len(feed()), 3)

    def test_parallel_story_workers_with_delayed_geography(self):
        if not self.query("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"):
            self.skipTest("PostgreSQL requires pgvector for the parallel pipeline test")
        for migration in sorted((Path(__file__).resolve().parents[1] / "sql").glob("00[2-6]*.sql")):
            self.query(migration.read_text(encoding="utf-8"))
        registry, aliases = load_registry(REGISTRY)
        publish_registry(self.connection, registry, aliases)
        encoder = EmbeddingEncoder()
        topics = TopicResolver(registry, aliases)
        quality = QualityScorer()

        def replay(geography_first):
            story_version = version_for(topics.version, self.version) + ("-geo-first" if geography_first else "-geo-last")
            contradiction_version = version_for_story(story_version)
            versions = (self.version, encoder.version, topics.version, quality.version,
                        story_version, contradiction_version)
            article_ids = []
            with self.connection, self.connection.cursor() as cur:
                for title in (
                    "В Минске (Беларусь) открыли выставку фотографий в музее города",
                    "В Минске (Беларусь) в музее города открылась выставка фотографий",
                    "В Минске (Россия) открыли выставку фотографий в музее города",
                ):
                    cur.execute("INSERT INTO articles (title) VALUES (%s) RETURNING id", (title,))
                    article_id, = cur.fetchone()
                    article_ids.append(article_id)
                    cur.executemany("""
                        INSERT INTO processing_jobs (article_id, article_revision, pipeline_version)
                        VALUES (%s, 1, %s)
                    """, [(article_id, version) for version in versions])
            completed = {version: Event() for version in versions}
            start_enrichment = Event()
            barrier = Barrier(7, timeout=30)
            checked_story_readiness = Barrier(2, timeout=30)

            def work(version, process):
                with closing(connect(self.dsn, connect_timeout=5)) as conn:
                    self.set_search_path(conn)
                    barrier.wait()
                    if version == self.version and not geography_first:
                        self.assertTrue(start_enrichment.wait(30))
                    if version == story_version:
                        if geography_first:
                            self.assertTrue(completed[self.version].wait(30))
                        else:
                            for dependency in (encoder.version, topics.version):
                                self.assertTrue(completed[dependency].wait(30))
                            self.assertFalse(process(conn), "A story ran before geography was ready")
                            checked_story_readiness.wait()
                            start_enrichment.set()
                    deadline = monotonic() + 30
                    while monotonic() < deadline:
                        if process(conn):
                            continue
                        with conn, conn.cursor() as cur:
                            cur.execute("""
                                SELECT status, last_error FROM processing_jobs
                                WHERE article_id = ANY(%s) AND pipeline_version = %s
                            """, (article_ids, version))
                            states = cur.fetchall()
                        if any(error for _, error in states):
                            raise AssertionError(states)
                        if states == [("done", None)] * len(article_ids):
                            completed[version].set()
                            return
                        sleep(0.02)
                    raise TimeoutError(f"Jobs for {version} did not finish")

            cluster = partial(process_story, topics_version=topics.version, version=story_version,
                              enrichment_version=self.version)
            runners = (
                (self.version, partial(news_worker.process_one, analyze=type(self).analyze)),
                (encoder.version, partial(queue.process_one, analyze=encoder, store_result=store_embedding)),
                (topics.version, partial(queue.process_one, analyze=topics, store_result=store_topics)),
                (quality.version, partial(queue.process_one, analyze=quality, store_result=store_quality)),
                (story_version, cluster),
                (story_version, cluster),
                (contradiction_version, partial(process_contradiction, stories_version=story_version,
                                                version=contradiction_version)),
            )
            with ThreadPoolExecutor(max_workers=len(runners)) as pool:
                tasks = [pool.submit(work, *runner) for runner in runners]
                for task in tasks:
                    task.result()
            self.assertEqual(self.query("""
                SELECT event_country_codes FROM current_article_enrichment
                WHERE article_id = ANY(%s) ORDER BY article_id
            """, (article_ids,)), [(["BY"],), (["BY"],), (["RU"],)])
            return self.query("""
                SELECT array_agg(article_id ORDER BY article_id)
                FROM current_story_articles WHERE pipeline_version = %s
                GROUP BY story_id ORDER BY min(article_id)
            """, (story_version,)), article_ids

        for geography_first in (True, False):
            with self.subTest(geography_first=geography_first):
                assignments, article_ids = replay(geography_first)
                self.assertEqual(assignments, [(article_ids[:2],), (article_ids[2:],)])

    def test_stories_wait_for_topics_and_use_hierarchy(self):
        if not self.query("SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"):
            self.skipTest("PostgreSQL requires pgvector for stories")
        for name in ("002_article_embeddings.sql", "003_article_quality.sql", "004_topics.sql",
                     "005_stories.sql", "006_article_contradictions.sql"):
            migration = Path(__file__).resolve().parents[1] / "sql" / name
            self.query(migration.read_text(encoding="utf-8"))
        registry, aliases = load_registry(REGISTRY)
        published = publish_registry(self.connection, registry, aliases)
        self.assertEqual(publish_registry(self.connection, registry, aliases), published)
        self.assertEqual(self.query("SELECT count(*) FROM topics"), [(len(registry["topics"]),)])
        topics_version = topic_version(registry)
        story_version = version_for(topics_version)

        def finish_inputs(title, topic, description=""):
            [(article_id,)] = self.query(
                "INSERT INTO articles(title, description) VALUES (%s, %s) RETURNING id", (title, description))
            for version in (story_version, VERSION, topics_version):
                self.query("""
                    INSERT INTO processing_jobs(article_id, article_revision, pipeline_version)
                    VALUES (%s, 1, %s)
                """, (article_id, version))
            self.assertFalse(process_story(self.connection, topics_version, story_version))
            embedding_job = queue.claim(self.connection, VERSION)
            self.assertTrue(queue.finish(self.connection, embedding_job, [1.0] + [0.0] * (DIMENSIONS - 1),
                                         store_embedding))
            topic_job = queue.claim(self.connection, topics_version)
            result = dict(registry_version=published, direct={topic: topic}, candidates=[])
            self.assertTrue(queue.finish(self.connection, topic_job, result, store_topics))
            self.assertTrue(process_story(self.connection, topics_version, story_version))
            return self.query("""
                SELECT story_id, match_reason FROM current_story_articles WHERE article_id = %s
            """, (article_id,))[0]

        headline = "Собянин назвал сроки открытия метро в Химках"
        first_id, reason = finish_inputs(headline, "metro")
        self.assertEqual(reason, "separate_event")
        second_id, reason = finish_inputs(headline, "public-transport")
        self.assertEqual((second_id, reason), (first_id, "topic_hierarchy"))
        third_id, reason = finish_inputs(headline, "football")
        self.assertNotEqual(first_id, third_id)
        self.assertEqual(reason, "separate_event")

        excerpt = "Мэрия подтвердила открытие новой пересадочной станции возле северного вокзала."
        original_story, _ = finish_inputs("Пассажиры получили новый маршрут", "metro", excerpt)
        paraphrase_story, reason = finish_inputs("Поезда начнут останавливаться у вокзала", "metro", excerpt)
        self.assertEqual((paraphrase_story, reason), (original_story, "direct_topic"))
        unrelated_story, _ = finish_inputs("У вокзала появится новая остановка", "football", excerpt)
        self.assertNotEqual(unrelated_story, original_story)

        statement = "19 декабря 2026 года Банк России установил ключевую ставку на уровне 10%."
        headline = "Банк России сообщил сегодняшнее решение по ключевой ставке"
        rate_story, _ = finish_inputs(headline, "key-rate", statement)
        other_story, _ = finish_inputs(headline, "key-rate", statement.replace("10%", "11%"))
        self.assertEqual(rate_story, other_story)
        contradiction_version = version_for_story(story_version)
        self.query("""
            INSERT INTO processing_jobs(article_id, article_revision, pipeline_version)
            SELECT s.article_id, a.content_revision, %s
            FROM current_story_articles AS s JOIN articles AS a ON a.id = s.article_id
            WHERE story_id = %s
        """, (contradiction_version, rate_story))
        self.assertTrue(process_contradiction(self.connection, story_version, contradiction_version))
        self.assertTrue(process_contradiction(self.connection, story_version, contradiction_version))
        self.assertEqual(self.query("SELECT status FROM current_article_contradictions"), [("possible_conflict",)])
