"""Pagination shared by every list endpoint."""

from __future__ import annotations

from rest_framework.pagination import PageNumberPagination
from rest_framework.response import Response


class StandardPagination(PageNumberPagination):
    """
    Page-number pagination that reports what the client needs to paginate.

    DRF's default response carries ``count``, ``next`` and ``previous`` but not
    the page number or the number of pages, so a client cannot render "page 3 of
    6" without deriving it from URLs. The frontend previously did
    ``data.results || data`` and rendered page one only -- so the archive showed
    20 of ~115 records and the on-screen "indexed records" figure was simply
    wrong.
    """

    page_size_query_param = 'page_size'
    max_page_size = 100

    def get_paginated_response(self, data):
        return Response({
            'count': self.page.paginator.count,
            'num_pages': self.page.paginator.num_pages,
            'current_page': self.page.number,
            'page_size': self.get_page_size(self.request),
            'next': self.get_next_link(),
            'previous': self.get_previous_link(),
            'results': data,
        })
