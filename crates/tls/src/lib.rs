//! One TLS setup for every HTTP client.
//!
//! reqwest builds a fresh certificate verifier for each client, and on Linux that reads and
//! parses the whole system root store each time. A client from [`client`] or [`builder`]
//! shares one verifier instead. It reads the store on the first handshake that needs it, rather
//! than on whichever thread builds the client, and again when a server's authority is not in it.

use std::fmt;
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::time::{Duration, Instant};

use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::{CertificateDer, ServerName, UnixTime};
use rustls::{CertificateError, ClientConfig, DigitallySignedStruct, SignatureScheme};
use rustls_platform_verifier::Verifier;

/// How long a read of the root store counts as current. A handshake that fails sooner does not
/// read it again, so a server nobody trusts cannot make every attempt parse the whole store.
const CURRENT_FOR: Duration = Duration::from_secs(5);

/// The setup reqwest would build for a client with its defaults, around the shared verifier.
/// `None` when the crypto provider refused it, which leaves clients to reqwest's own setup.
static CONFIG: LazyLock<Option<ClientConfig>> = LazyLock::new(config);

/// The plain client behind [`client`].
static CLIENT: LazyLock<reqwest::Client> = LazyLock::new(|| builder().build().unwrap_or_default());

/// The setup behind [`websocket`].
static WEBSOCKET: LazyLock<Option<Arc<ClientConfig>>> = LazyLock::new(|| {
    let mut config = CONFIG.clone()?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Some(Arc::new(config))
});

type Loaded = Result<Arc<dyn ServerCertVerifier>, rustls::Error>;

/// The platform verifier, made the first time a handshake needs it. It is made again when it
/// could not be made or does not know an authority, which the user may have installed since.
struct Roots {
    provider: Arc<CryptoProvider>,
    load: fn(Arc<CryptoProvider>) -> Loaded,
    current_for: Duration,
    held: Mutex<Option<Held>>,
}

/// What the last read of the root store came to, and when that was.
struct Held {
    loaded: Loaded,
    read: Instant,
}

/// A client with reqwest's defaults and the shared verifier. Clones share one connection pool,
/// so a caller that wants its own timeout sets it on each request.
pub fn client() -> reqwest::Client {
    CLIENT.clone()
}

/// reqwest's builder with the shared verifier. Its TLS setup offers HTTP/2 and HTTP/1.1 the way
/// reqwest does by default, so a client held to HTTP/1 cannot be built from it.
#[expect(
    clippy::disallowed_methods,
    reason = "every other client is built from this one"
)]
pub fn builder() -> reqwest::ClientBuilder {
    let builder = reqwest::Client::builder();
    match CONFIG.as_ref() {
        Some(config) => builder.use_preconfigured_tls(config.clone()),
        None => builder,
    }
}

/// The shared TLS setup for a WebSocket, whose handshake needs HTTP/1.1. The certificates are
/// checked by the system, since a phone keeps no root certificates in files. `None` leaves the
/// caller to the setup of its own library.
pub fn websocket() -> Option<Arc<ClientConfig>> {
    WEBSOCKET.clone()
}

impl Roots {
    fn new(
        provider: Arc<CryptoProvider>,
        load: fn(Arc<CryptoProvider>) -> Loaded,
        current_for: Duration,
    ) -> Self {
        Self {
            provider,
            load,
            current_for,
            held: Mutex::new(None),
        }
    }

    /// The verifier held, made first when there is none.
    fn current(&self) -> Loaded {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        match &*held {
            Some(Held { loaded: Ok(it), .. }) => Ok(it.clone()),
            _ => self.read(&mut held),
        }
    }

    /// A verifier made after `seen`, or `seen` itself while that is still current.
    fn newer_than(&self, seen: &Arc<dyn ServerCertVerifier>) -> Loaded {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        match &*held {
            Some(Held { loaded: Ok(it), .. }) if !Arc::ptr_eq(it, seen) => Ok(it.clone()),
            _ => self.read(&mut held),
        }
    }

    /// Reads the root store into `held`, or answers what it holds when that is still current.
    fn read(&self, held: &mut Option<Held>) -> Loaded {
        if let Some(Held { loaded, read }) = held
            && read.elapsed() < self.current_for
        {
            return loaded.clone();
        }
        let loaded = (self.load)(self.provider.clone());
        *held = Some(Held {
            loaded: loaded.clone(),
            read: Instant::now(),
        });
        loaded
    }
}

impl fmt::Debug for Roots {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Roots").finish_non_exhaustive()
    }
}

impl ServerCertVerifier for Roots {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        let verify = |verifier: &dyn ServerCertVerifier| {
            verifier.verify_server_cert(end_entity, intermediates, server_name, ocsp_response, now)
        };
        let verifier = self.current()?;
        let verified = verify(&*verifier);
        let Err(rustls::Error::InvalidCertificate(CertificateError::UnknownIssuer)) = verified
        else {
            return verified;
        };
        let fresh = self.newer_than(&verifier)?;
        match Arc::ptr_eq(&fresh, &verifier) {
            true => verified,
            false => verify(&*fresh),
        }
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.current()?.verify_tls12_signature(message, cert, dss)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.current()?.verify_tls13_signature(message, cert, dss)
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        match self.current() {
            Ok(verifier) => verifier.supported_verify_schemes(),
            Err(_) => self
                .provider
                .signature_verification_algorithms
                .supported_schemes(),
        }
    }
}

fn platform(provider: Arc<CryptoProvider>) -> Loaded {
    Ok(Arc::new(Verifier::new(provider)?))
}

/// Builds the shared setup with the crypto provider the app installed, or ring when none is.
fn config() -> Option<ClientConfig> {
    let provider = CryptoProvider::get_default()
        .cloned()
        .unwrap_or_else(|| Arc::new(rustls::crypto::ring::default_provider()));
    let roots = Arc::new(Roots::new(provider.clone(), platform, CURRENT_FOR));
    let mut config = ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(rustls::ALL_VERSIONS)
        .inspect_err(|error| log::warn!("tls: cannot share one tls setup: {error}"))
        .ok()?
        .dangerous()
        .with_custom_certificate_verifier(roots)
        .with_no_client_auth();
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Some(config)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    /// A store that knows the authority of every server or of none.
    #[derive(Debug)]
    struct Store {
        knows: bool,
    }

    impl ServerCertVerifier for Store {
        fn verify_server_cert(
            &self,
            _: &CertificateDer<'_>,
            _: &[CertificateDer<'_>],
            _: &ServerName<'_>,
            _: &[u8],
            _: UnixTime,
        ) -> Result<ServerCertVerified, rustls::Error> {
            match self.knows {
                true => Ok(ServerCertVerified::assertion()),
                false => Err(CertificateError::UnknownIssuer.into()),
            }
        }

        fn verify_tls12_signature(
            &self,
            _: &[u8],
            _: &CertificateDer<'_>,
            _: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, rustls::Error> {
            Ok(HandshakeSignatureValid::assertion())
        }

        fn verify_tls13_signature(
            &self,
            _: &[u8],
            _: &CertificateDer<'_>,
            _: &DigitallySignedStruct,
        ) -> Result<HandshakeSignatureValid, rustls::Error> {
            Ok(HandshakeSignatureValid::assertion())
        }

        fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
            Vec::new()
        }
    }

    fn accepts(roots: &Roots) -> bool {
        roots
            .verify_server_cert(
                &CertificateDer::from(Vec::new()),
                &[],
                &ServerName::try_from("music.test").unwrap(),
                &[],
                UnixTime::now(),
            )
            .is_ok()
    }

    fn roots(load: fn(Arc<CryptoProvider>) -> Loaded, current_for: Duration) -> Roots {
        let provider = Arc::new(rustls::crypto::ring::default_provider());
        Roots::new(provider, load, current_for)
    }

    #[test]
    fn an_authority_installed_later_is_found_without_a_restart() {
        static READS: AtomicUsize = AtomicUsize::new(0);
        let roots = roots(
            |_| {
                let knows = READS.fetch_add(1, Ordering::Relaxed) > 0;
                Ok(Arc::new(Store { knows }))
            },
            Duration::ZERO,
        );

        assert!(accepts(&roots));
        assert!(accepts(&roots));
        assert_eq!(READS.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_store_that_could_not_be_read_is_read_again() {
        static READS: AtomicUsize = AtomicUsize::new(0);
        let roots = roots(
            |_| match READS.fetch_add(1, Ordering::Relaxed) {
                0 => Err(rustls::Error::General("no roots".into())),
                _ => Ok(Arc::new(Store { knows: true })),
            },
            Duration::ZERO,
        );

        assert!(!accepts(&roots));
        assert!(accepts(&roots));
    }

    #[test]
    fn an_untrusted_server_does_not_read_the_store_at_every_attempt() {
        static READS: AtomicUsize = AtomicUsize::new(0);
        let roots = roots(
            |_| {
                READS.fetch_add(1, Ordering::Relaxed);
                Ok(Arc::new(Store { knows: false }))
            },
            Duration::from_secs(3600),
        );

        assert!(!accepts(&roots));
        assert!(!accepts(&roots));
        assert_eq!(READS.load(Ordering::Relaxed), 1);
    }
}
