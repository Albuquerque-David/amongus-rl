// Wraps every page: the starfield background (where docusaurus.config.js customFields.starfield turns it on, and the reader's star button
// allows it) and the easter egg's pet.
import React, {useEffect, useState} from 'react';
import {useLocation} from '@docusaurus/router';
import useBaseUrl from '@docusaurus/useBaseUrl';
import useDocusaurusContext from '@docusaurus/useDocusaurusContext';
import Pet from '@site/src/components/Logo/Pet';
import Starfield from '@site/src/components/Starfield';
import {starsOn} from '@site/src/components/Starfield/pref';

export default function Root({children}) {
  const {siteConfig} = useDocusaurusContext();
  const where = siteConfig.customFields?.starfield || {landing: true, docs: false};
  const home = useBaseUrl('/');
  const onLanding = useLocation().pathname === home;
  const [pref, setPref] = useState(true); // the reader's star button
  useEffect(() => {
    const refresh = () => setPref(starsOn());
    refresh();
    window.addEventListener('aurl-stars', refresh);
    return () => window.removeEventListener('aurl-stars', refresh);
  }, []);
  const stars = pref && (onLanding ? where.landing : where.docs);
  return (
    <>
      {stars && <Starfield />}
      {children}
      <Pet />
    </>
  );
}
