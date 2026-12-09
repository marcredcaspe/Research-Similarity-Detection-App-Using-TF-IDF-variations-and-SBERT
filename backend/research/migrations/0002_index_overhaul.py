"""
Schema overhaul for the indexing rework.

Three things happen here beyond the field changes.

1. ``ResearchArchive.title_hash`` is populated for existing rows, so duplicate
   detection works on an archive that predates the column.

2. ``LexicalIndex.tfidf_data`` is dropped and replaced by ``tokens``. The old
   column held per-term TF-IDF weights computed over a corpus of one document, so
   every IDF in it was the same constant and the data carried no information --
   and nothing read it. It is not migrated because there is nothing worth
   migrating; ``manage.py reindex`` rebuilds the token lists.

3. Stored SBERT embeddings are cleared. They were written with ``pickle.dumps``
   and are now read as raw float32 bytes, so leaving them in place would have
   them silently misinterpreted as garbage vectors -- which would produce
   plausible-looking but meaningless semantic scores. Clearing them makes the
   documents fall back to live encoding, and ``manage.py reindex`` restores them
   properly.

After running this migration, run::

    python manage.py reindex
"""

from django.db import migrations, models
import django.db.models.deletion


def populate_title_hashes(apps, schema_editor):
    """Fill in title_hash for rows that predate the column."""
    import hashlib

    ResearchArchive = apps.get_model('research', 'ResearchArchive')
    updates = []
    for record in ResearchArchive.objects.all().only('id', 'title'):
        normalized = ' '.join((record.title or '').split()).casefold()
        record.title_hash = hashlib.sha256(normalized.encode('utf-8')).hexdigest()
        updates.append(record)
    if updates:
        ResearchArchive.objects.bulk_update(updates, ['title_hash'], batch_size=500)


def clear_title_hashes(apps, schema_editor):
    """Reverse: blank the column so it can be dropped cleanly."""
    ResearchArchive = apps.get_model('research', 'ResearchArchive')
    ResearchArchive.objects.update(title_hash='')


def clear_pickled_vectors(apps, schema_editor):
    """
    Discard embeddings written in the old pickle format.

    Deleting the rows rather than blanking them: a SemanticVector row with an
    empty blob is indistinguishable from a failed encode, and the reindex command
    recreates the rows anyway.
    """
    SemanticVector = apps.get_model('research', 'SemanticVector')
    SemanticVector.objects.all().delete()


def noop_reverse(apps, schema_editor):
    """Reverse is a no-op: the pickled vectors are already gone."""


class Migration(migrations.Migration):

    dependencies = [
        ('research', '0001_initial'),
    ]

    operations = [
        # ── ResearchArchive ────────────────────────────────────────────
        migrations.AddField(
            model_name='researcharchive',
            name='title_hash',
            field=models.CharField(
                db_index=True, default='', editable=False, max_length=64,
                help_text='SHA-256 of the case-folded, whitespace-normalised title.',
            ),
        ),
        migrations.RunPython(populate_title_hashes, clear_title_hashes),
        migrations.AddIndex(
            model_name='researcharchive',
            index=models.Index(
                fields=['-created_at'], name='research_created_idx'
            ),
        ),

        # ── LexicalIndex: tokens replace the meaningless weight dict ───
        migrations.RemoveField(model_name='lexicalindex', name='tfidf_data'),
        migrations.AddField(
            model_name='lexicalindex',
            name='tokens',
            field=models.JSONField(
                default=list,
                help_text='Preprocessed token list, in document order.',
            ),
        ),
        migrations.AddField(
            model_name='lexicalindex',
            name='token_count',
            field=models.PositiveIntegerField(default=0),
        ),
        migrations.AddField(
            model_name='lexicalindex',
            name='backend',
            field=models.CharField(default='spacy', max_length=32),
        ),
        migrations.AddField(
            model_name='lexicalindex',
            name='source_hash',
            field=models.CharField(blank=True, default='', max_length=64),
        ),
        migrations.AddField(
            model_name='lexicalindex',
            name='updated_at',
            field=models.DateTimeField(auto_now=True),
        ),
        migrations.AlterModelOptions(
            name='lexicalindex',
            options={'verbose_name_plural': 'lexical indexes'},
        ),

        # ── SemanticVector: raw float32 bytes replace pickle ───────────
        migrations.RunPython(clear_pickled_vectors, noop_reverse),
        migrations.AddField(
            model_name='semanticvector',
            name='dimension',
            field=models.PositiveIntegerField(
                default=0,
                help_text='Embedding length, so a corrupt row is detectable.',
            ),
        ),
        migrations.AddField(
            model_name='semanticvector',
            name='source_hash',
            field=models.CharField(blank=True, default='', max_length=64),
        ),
        migrations.AddField(
            model_name='semanticvector',
            name='updated_at',
            field=models.DateTimeField(auto_now=True),
        ),
        migrations.AlterField(
            model_name='semanticvector',
            name='vector_blob',
            field=models.BinaryField(
                help_text='Raw little-endian float32 embedding bytes.',
            ),
        ),
        migrations.AddIndex(
            model_name='semanticvector',
            index=models.Index(fields=['model_name'], name='vector_model_idx'),
        ),

        # ── SimilarityLog: record the configuration behind each score ──
        migrations.AddField(
            model_name='similaritylog',
            name='mode',
            field=models.CharField(
                default='hybrid', max_length=16,
                help_text='Scoring mode in force for this comparison.',
            ),
        ),
        migrations.AddField(
            model_name='similaritylog',
            name='tfidf_variant',
            field=models.CharField(
                default='raw', max_length=24,
                help_text='TF-IDF variant in force for this comparison.',
            ),
        ),
        migrations.AddField(
            model_name='similaritylog',
            name='degraded',
            field=models.BooleanField(
                default=False,
                help_text='True if a component was unavailable and the mode fell back.',
            ),
        ),
        migrations.AddField(
            model_name='similaritylog',
            name='documents_compared',
            field=models.PositiveIntegerField(default=0),
        ),
        migrations.AddField(
            model_name='similaritylog',
            name='top_score',
            field=models.FloatField(
                default=0.0,
                help_text='Highest score returned, denormalised for history listings.',
            ),
        ),
        migrations.AlterField(
            model_name='similaritylog',
            name='results_json',
            field=models.JSONField(
                default=list,
                help_text='Ranked summaries: id, title and scores. No breakdowns.',
            ),
        ),
        migrations.AddIndex(
            model_name='similaritylog',
            index=models.Index(
                fields=['user', '-created_at'], name='log_user_created_idx'
            ),
        ),
    ]
