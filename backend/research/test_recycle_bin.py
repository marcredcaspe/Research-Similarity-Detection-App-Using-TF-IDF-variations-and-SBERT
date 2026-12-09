"""Tests for the recycle bin added after the ISO/IEC 25010 evaluation."""

from __future__ import annotations

from datetime import timedelta

from django.urls import reverse
from django.utils import timezone
from rest_framework import status
from rest_framework.test import APITestCase

from accounts.models import User
from config.test_utils import no_throttling
from research.models import RECYCLE_BIN_DAYS, ResearchArchive

ABSTRACT = ('This study develops a web-based system that records and tracks laboratory '
            'equipment loans for the college, with due-date reminders for borrowers.')


class RecycleBinTests(APITestCase):

    def setUp(self):
        self._throttle = no_throttling()
        self._throttle.__enter__()
        self.addCleanup(self._throttle.__exit__, None, None, None)
        self.student = User.objects.create_user(
            username='student', email='student@ccis.edu', password='StudentPass!234')
        self.faculty = User.objects.create_user(
            username='faculty', email='faculty@ccis.edu', password='FacultyPass!234',
            role=User.Role.FACULTY)
        self.record = ResearchArchive.objects.create(
            title='Equipment Borrowing System for the Computer Laboratory', abstract=ABSTRACT)

    def _remove(self):
        self.client.force_authenticate(self.faculty)
        return self.client.delete(reverse('research-delete', args=[self.record.pk]))

    def test_remove_moves_to_bin_instead_of_deleting(self):
        self.assertEqual(self._remove().status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(ResearchArchive.objects.filter(pk=self.record.pk).exists())
        binned = ResearchArchive.all_objects.get(pk=self.record.pk)
        self.assertIsNotNone(binned.deleted_at)
        self.assertEqual(binned.deleted_by, self.faculty)
        listed = self.client.get(reverse('research-bin'))
        self.assertEqual([r['id'] for r in listed.data['results']], [self.record.pk])
        self.assertEqual(listed.data['retention_days'], RECYCLE_BIN_DAYS)
        # Gone from the public archive list.
        archive = self.client.get(reverse('research-list'))
        self.assertNotIn(self.record.pk, [r['id'] for r in archive.data['results']])

    def test_restore_returns_it_to_the_archive(self):
        self._remove()
        response = self.client.post(reverse('research-bin-restore', args=[self.record.pk]))
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertTrue(ResearchArchive.objects.filter(pk=self.record.pk).exists())

    def test_restore_refuses_a_duplicate_title(self):
        self._remove()
        ResearchArchive.objects.create(title=self.record.title, abstract=ABSTRACT)
        response = self.client.post(reverse('research-bin-restore', args=[self.record.pk]))
        self.assertEqual(response.status_code, status.HTTP_409_CONFLICT)

    def test_purge_deletes_for_good(self):
        self._remove()
        response = self.client.delete(reverse('research-bin-purge', args=[self.record.pk]))
        self.assertEqual(response.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(ResearchArchive.all_objects.filter(pk=self.record.pk).exists())

    def test_expired_items_are_purged_when_the_bin_is_opened(self):
        self._remove()
        ResearchArchive.all_objects.filter(pk=self.record.pk).update(
            deleted_at=timezone.now() - timedelta(days=RECYCLE_BIN_DAYS + 1))
        response = self.client.get(reverse('research-bin'))
        self.assertEqual(response.data['results'], [])
        self.assertFalse(ResearchArchive.all_objects.filter(pk=self.record.pk).exists())

    def test_students_cannot_use_the_bin(self):
        self._remove()
        self.client.force_authenticate(self.student)
        self.assertEqual(self.client.get(reverse('research-bin')).status_code, 403)
        self.assertEqual(self.client.post(
            reverse('research-bin-restore', args=[self.record.pk])).status_code, 403)

    def test_live_record_cannot_be_purged_through_the_bin(self):
        self.client.force_authenticate(self.faculty)
        response = self.client.delete(reverse('research-bin-purge', args=[self.record.pk]))
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)
        self.assertTrue(ResearchArchive.objects.filter(pk=self.record.pk).exists())
