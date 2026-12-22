// The navbar's brand: the project's mark (with the easter egg) and the site title, linking to the landing page.
import React from 'react';
import Link from '@docusaurus/Link';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import LogoMark from '@site/src/components/Logo';

export default function Logo({titleClassName, ...props}) {
  const {siteConfig} = useDocusaurusContext();
  return (
    <Link to="/" {...props} aria-label={`${siteConfig.title}, home`}>
      <LogoMark height={30} className="navbar__logo" />
      {siteConfig.title && <b className={titleClassName}>{siteConfig.title}</b>}
    </Link>
  );
}
