"""
Turn ``username`` into a plain display name.

``AbstractUser.username`` arrives with ``unique=True`` and
``UnicodeUsernameValidator``, which allows only letters, digits and ``@ . + - _``.
Since ``USERNAME_FIELD`` is ``email``, that column is not an identifier here -- the
registration form asks for a name and the interface renders it as the account's
display name.

The inherited constraints therefore caused two real failures:

- A name containing a space was rejected with "Enter a valid username", so
  "Juan Dela Cruz" could not register.
- Two people sharing a display name could not both hold an account.

This migration drops the uniqueness constraint and the validator. No data
changes: every existing value remains valid under the looser field.
"""

from django.db import migrations, models


class Migration(migrations.Migration):

    dependencies = [
        ('accounts', '0001_initial'),
    ]

    operations = [
        migrations.AlterField(
            model_name='user',
            name='username',
            field=models.CharField(
                max_length=150,
                verbose_name='display name',
                help_text=(
                    'Name shown in the interface. Not a login identifier -- '
                    'authentication uses the email address.'
                ),
            ),
        ),
        migrations.AddIndex(
            model_name='loginmonitor',
            index=models.Index(
                fields=['-login_time'], name='login_time_idx'
            ),
        ),
        migrations.AddIndex(
            model_name='loginmonitor',
            index=models.Index(
                fields=['success', '-login_time'], name='login_success_idx'
            ),
        ),
    ]
