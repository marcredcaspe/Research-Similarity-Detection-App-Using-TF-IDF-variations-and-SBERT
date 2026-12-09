/*
 * The identity mark.
 *
 * A C for the college, holding a lamp for the proposal being checked. Two
 * details make it this app's mark rather than a generic bright-idea logo:
 *
 *   - the notch inside the glass is a Venn lens, the overlap of two sets,
 *     which is the one thing this system actually computes;
 *   - the three marks leaving the lamp ascend rather than sitting equal, so
 *     they read as a rising score rather than as light.
 *
 * Drawn rather than imported so it inherits the orange tokens and stays sharp
 * at any size.
 *
 * No masks. A mask would be the obvious way to cut the lens out of the glass,
 * but Chromium rasterises mask content at roughly one sample per user unit and
 * then scales the result, so a masked edge visibly facets once the mark is
 * shown much above its drawn size. The hole is a second sub-path on the lamp
 * instead, cut by fill-rule, which stays vector at any zoom. That constraint
 * is also why the lamp clears the ring by an even 3.35 units rather than
 * biting into it.
 *
 * The ring is cut with butt caps, not round ones: a radial cut reads as the
 * terminal of a letter C, where a round cap reads as a blob on the end of a
 * stroke. The gradient is in user space, not the default object bounding box,
 * so one light-to-dark sweep crosses the whole mark instead of restarting
 * inside every shape.
 *
 * Geometry lives in two places: public/favicon.svg is the same drawing with
 * literal colours, since a favicon is fetched outside the document and cannot
 * read CSS custom properties. Change one, change the other.
 */

export function BrandMark({ className = 'brand-mark', title }) {
  return (
    <svg
      className={className}
      viewBox="0 0 68 64"
      role={title ? 'img' : undefined}
      aria-hidden={title ? undefined : 'true'}
      focusable="false"
    >
      {title && <title>{title}</title>}

      <defs>
        <linearGradient
          id="brand-grad"
          gradientUnits="userSpaceOnUse"
          x1="5"
          y1="5"
          x2="58"
          y2="58"
        >
          <stop offset="0" stopColor="var(--orange-400)" />
          <stop offset="1" stopColor="var(--orange-700)" />
        </linearGradient>
      </defs>

      <g fill="url(#brand-grad)">
        <path
          d="M41.64 17.37A20 20 0 1 0 41.64 46.63"
          fill="none"
          stroke="url(#brand-grad)"
          strokeWidth="10.5"
          strokeLinecap="butt"
        />

        {/* Glass and waisted neck as the outer sub-path; the Venn lens as the
         * inner one, which fill-rule turns into a hole. */}
        <path
          fillRule="evenodd"
          d="M37.45 25.63A11.4 11.4 0 1 0 37.45 38.37
             C39.6 37.8 41 36.8 41.6 35.3
             L45 35.3 L45 28.7 L41.6 28.7
             C41 27.2 39.6 26.2 37.45 25.63Z
             M28 26.92A5.9 5.9 0 0 1 28 37.08A5.9 5.9 0 0 1 28 26.92Z"
        />

        {/* The base, wider than the neck it meets. That step is what reads as
         * a lamp rather than a handle. */}
        <rect x="44" y="26.2" width="8" height="11.6" rx="2.4" />

        <rect x="54.5" y="29" width="2.6" height="6" rx="1.3" />
        <rect x="58.5" y="26.5" width="2.6" height="11" rx="1.3" />
        <rect x="62.5" y="24" width="2.6" height="16" rx="1.3" />
      </g>
    </svg>
  )
}
